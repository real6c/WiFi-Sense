import cv2
import numpy as np
import serial
import csv
import time
import threading

# --- CONFIGURATION ---
SERIAL_PORT = '/dev/ttyACM0'  # Update to your XIAO port
BAUD_RATE = 115200
VIDEO_SOURCE = 6      # 6 is UVC Gadget (external webcam)
CSI_OUT = "csi_data.csv"
VIDEO_OUT = "ground_truth.mp4"
FRAME_LOG_OUT = "frame_timestamps.csv"

# --- GLOBALS FOR SYNC ---
running = True
script_start_time = 0
sync_triggered = False
sync_timestamp = 0.0
csi_sync_logged = False

def csi_thread():
    global running, sync_triggered, sync_timestamp, csi_sync_logged
    print(f"[CSI] Opening {SERIAL_PORT}...")
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        with open(CSI_OUT, 'w', newline='') as f:
            writer = csv.writer(f)
            # Header: timestamp + 128 subcarriers
            writer.writerow(["timestamp"] + [f"s{i}" for i in range(128)])
            
            while running:
                # 1. Check if the video thread just triggered the flash
                if sync_triggered and not csi_sync_logged:
                    # Inject a perfect sync marker into the CSI data stream
                    writer.writerow([sync_timestamp, "SYNC_FLASH"] + ["0"] * 127)
                    csi_sync_logged = True
                    print("[CSI] --- SYNC MARKER LOGGED IN CSV ---")

                # 2. Normal CSI logging
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if line.startswith("CSI_DATA"):
                    ts = time.time()
                    raw_values = line.split(",")[1:-1]
                    if len(raw_values) >= 128:
                        writer.writerow([ts] + raw_values[:128])
    except Exception as e:
        print(f"[CSI ERROR] {e}")
    finally:
        print("[CSI] Closing serial.")

def video_thread():
    global running, sync_triggered, sync_timestamp, script_start_time
    cap = cv2.VideoCapture(VIDEO_SOURCE, cv2.CAP_V4L2)
    
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    
    if not cap.isOpened():
        print(f"[VIDEO ERROR] Could not open webcam at index {VIDEO_SOURCE}.")
        running = False
        return
        
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (width, height))
    
    print(f"[VIDEO] Recording at {width}x{height} @ {fps}fps...")
    
    # Mark the exact moment the video loop starts
    script_start_time = time.time()
    
    with open(FRAME_LOG_OUT, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["frame_index", "timestamp"])
        
        frame_count = 0
        while running:
            ret, frame = cap.read()
            if not ret:
                break
            
            ts = time.time()
            out.write(frame)
            writer.writerow([frame_count, ts])
            
            # --- SCREEN FLASH LOGIC ---
            # If 10 seconds have passed, trigger the flash flag
            if not sync_triggered and (ts - script_start_time) >= 10.0:
                sync_triggered = True
                sync_timestamp = ts # Lock in the exact timestamp
                print("\n[VIDEO] --- SCREEN FLASH EXECUTED ---")
                print(">>> Turn the camera around and start your walk! <<<\n")
            
            # Keep the screen pure white for 1 full second so the camera can't miss it
            if sync_triggered and (ts - sync_timestamp) < 1.0:
                display_frame = np.ones(frame.shape, dtype=np.uint8) * 255
            else:
                display_frame = frame
                
            cv2.imshow('Capture - Press Q to stop', display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                running = False
            
            frame_count += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("[VIDEO] Recording stopped.")

if __name__ == "__main__":
    t1 = threading.Thread(target=csi_thread)
    t2 = threading.Thread(target=video_thread)
    
    t1.start()
    t2.start()
    
    print("\n--- RECORDING STARTED ---")
    print("1. Point your webcam directly at this laptop screen.")
    print("2. Wait 10 seconds for the white flash.")
    print("3. After the flash, turn the webcam to view the room and begin.")
    
    try:
        while running:
            time.sleep(0.1)
    except KeyboardInterrupt:
        running = False
        
    t1.join()
    t2.join()
    print("\n--- ALL DATA SAVED ---")