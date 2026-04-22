import cv2
import numpy as np
import serial
import time
import threading
import torch

# Import the architecture you built in train_model.py
# Make sure train_model.py is in the same folder and has the __main__ guard!
from train_model import CSIMaskDecoder

# --- CONFIGURATION ---
SERIAL_PORT = '/dev/ttyACM0'  # Your XIAO ESP32-C3 port
BAUD_RATE = 115200
VIDEO_SOURCE = 6              # Your webcam
MODEL_PATH = 'best_csi_segmentation_model.pth'

# --- ⚠️ CRITICAL MLOps STEP: PASTE YOUR TRAINING STATS HERE ⚠️ ---
# You must print(mean.tolist()) and print(std.tolist()) in your training script
# and paste those exact arrays here. The model is blind without them.
TRAIN_MEAN = np.array([0.0, 13.92636775970459, 16.154417037963867, 16.15212059020996, 15.822937965393066, 15.058761596679688, 14.336050987243652, 13.62619400024414, 12.591456413269043, 11.775691032409668, 10.641684532165527, 10.189234733581543, 9.63604736328125, 10.301544189453125, 10.845032691955566, 11.775976181030273, 12.772705078125, 13.631268501281738, 13.752352714538574, 13.76717472076416, 13.557550430297852, 13.492131233215332, 12.88803768157959, 12.438359260559082, 11.88631820678711, 10.914277076721191, 9.987351417541504, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12.510706901550293, 11.888073921203613, 11.06552791595459, 10.076980590820312, 9.1328706741333, 8.739642143249512, 9.22082233428955, 10.4371337890625, 11.51860523223877, 12.839768409729004, 14.034286499023438, 14.536654472351074, 15.134735107421875, 15.227235794067383, 15.333518028259277, 15.378462791442871, 14.942172050476074, 14.28714656829834, 13.442529678344727, 12.698110580444336, 11.789395332336426, 10.411499977111816, 10.447837829589844, 10.690792083740234, 11.780756950378418, 13.727523803710938])
TRAIN_STD = np.array([9.99999993922529e-09, 2.0949716567993164, 2.498857021331787, 2.7948477268218994, 2.6582748889923096, 2.0718698501586914, 1.8381062746047974, 1.8634229898452759, 2.3853306770324707, 2.9313266277313232, 3.850172281265259, 4.217120170593262, 4.548807144165039, 4.016488075256348, 3.4879047870635986, 2.7775163650512695, 2.147611618041992, 1.9957298040390015, 2.0854249000549316, 2.243861198425293, 2.413113832473755, 2.5379831790924072, 2.526805877685547, 2.5963191986083984, 2.879056930541992, 3.4739246368408203, 4.121090412139893, 9.99999993922529e-09, 9.99999993922529e-09, 9.99999993922529e-09, 9.99999993922529e-09, 9.99999993922529e-09, 9.99999993922529e-09, 9.99999993922529e-09, 9.99999993922529e-09, 9.99999993922529e-09, 9.99999993922529e-09, 9.99999993922529e-09, 2.6605165004730225, 2.5243234634399414, 2.5936431884765625, 3.1708390712738037, 3.8896706104278564, 4.400684356689453, 4.270836353302002, 3.521627426147461, 2.7711188793182373, 2.1679117679595947, 2.4785351753234863, 2.8972654342651367, 3.532489061355591, 3.721160411834717, 3.900763988494873, 3.6496458053588867, 2.993075370788574, 2.3181300163269043, 2.0539205074310303, 2.220663070678711, 3.2178375720977783, 4.697655200958252, 5.028331756591797, 5.005026340484619, 3.894482374191284, 2.53556752204895])

# --- GLOBALS --- 
running = True
latest_csi_tensor = None
csi_lock = threading.Lock()

# --- 1. SETUP PYTORCH ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[SYSTEM] Booting Neural Engine on: {device}")
model = CSIMaskDecoder().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# --- 2. THE RADIO LISTENER THREAD ---
def csi_thread():
    global running, latest_csi_tensor
    print(f"[CSI] Connecting to ESP32 on {SERIAL_PORT}...")
    
    # --- CALIBRATION VARIABLES ---
    calibration_samples = []
    CALIBRATION_TARGET = 100 # ~2-3 seconds of data
    calibration_offset = np.zeros(64)
    is_calibrated = False

    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print("\n>>> CALIBRATING: STAND PERFECTLY STILL OFF-CAMERA <<<")
        
        while running:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            
            if line.startswith("CSI_DATA"):
                raw_values = line.split(",")[1:-1]
                
                if len(raw_values) >= 128:
                    try:
                        re_im = np.array(raw_values[:128], dtype=np.float32)
                        reshaped = re_im.reshape(64, 2)
                        amps = np.sqrt(np.sum(reshaped**2, axis=1))
                        
                        # --- CALIBRATION PHASE ---
                        if not is_calibrated:
                            calibration_samples.append(amps)
                            if len(calibration_samples) >= CALIBRATION_TARGET:
                                current_room_mean = np.mean(calibration_samples, axis=0)
                                # Calculate how much the room shifted since training
                                calibration_offset = current_room_mean - TRAIN_MEAN
                                is_calibrated = True
                                print("\n[CSI] CALIBRATION COMPLETE. BEGIN TRACKING.\n")
                            continue # Skip inference until calibrated
                        
                        # --- LIVE INFERENCE PHASE ---
                        # 1. Strip the environmental drift
                        corrected_amps = amps - calibration_offset
                        
                        # 2. Normalize using the training stats
                        norm_amps = (corrected_amps - TRAIN_MEAN) / TRAIN_STD
                        
                        tensor = torch.tensor(norm_amps, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                        
                        with csi_lock:
                            latest_csi_tensor = tensor
                            
                    except Exception as e:
                        pass
    except Exception as e:
        print(f"[CSI ERROR] {e}")
    finally:
        print("[CSI] Closing serial port.")

# --- 3. THE VISION & INFERENCE THREAD ---
def video_thread():
    global running, latest_csi_tensor
    cap = cv2.VideoCapture(VIDEO_SOURCE, cv2.CAP_V4L2)
    
    # Try MJPG first to prevent select() timeouts over USB
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    
    if not cap.isOpened():
        print(f"[VIDEO ERROR] Could not open webcam.")
        running = False
        return

    print("[VIDEO] Live tracking initiated...")
    
    # State variable for temporal smoothing
    smoothed_mask = np.zeros((64, 64), dtype=np.float32)
    alpha = 0.4 # Smoothing factor
    
    while running:
        ret, frame = cap.read()
        if not ret: break
        
        # Grab the most recent CSI tensor
        with csi_lock:
            input_tensor = latest_csi_tensor
            
        if input_tensor is not None:
            # Run inference
            with torch.no_grad():
                output = model(input_tensor)
                pred_mask = torch.sigmoid(output).squeeze().cpu().numpy()
            
            # Temporal Smoothing
            smoothed_mask = (alpha * pred_mask) + ((1 - alpha) * smoothed_mask)
            
            # Threshold to Binary
            binary_mask = (smoothed_mask > 0.4).astype(np.uint8) * 255
            
            # Morphological Denoising
            kernel = np.ones((3,3), np.uint8)
            clean_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
            
            # Upscale the 64x64 mask to match the webcam frame
            h, w = frame.shape[:2]
            resized_mask = cv2.resize(clean_mask, (w, h), interpolation=cv2.INTER_LINEAR)
            
            # --- CREATE THE OVERLAY ---
            # Create a blank green image
            color_overlay = np.zeros_like(frame)
            color_overlay[:, :, 1] = resized_mask # Set Green channel based on mask
            
            # Blend the green mask over the original webcam frame (opacity = 0.5)
            cv2.addWeighted(color_overlay, 0.5, frame, 1.0, 0, frame)
            
            # Add HUD text
            cv2.putText(frame, "CSI NEURAL TRACKING: ACTIVE", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
        cv2.imshow('Live RF Fusion - Press Q to Quit', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            running = False

    cap.release()
    cv2.destroyAllWindows()

# --- RUN NATIVE ---
if __name__ == "__main__":
    t1 = threading.Thread(target=csi_thread)
    t2 = threading.Thread(target=video_thread)
    
    t1.start()
    t2.start()
    
    try:
        while running:
            time.sleep(0.1)
    except KeyboardInterrupt:
        running = False
        
    t1.join()
    t2.join()
    print("[SYSTEM] Shutting down.")