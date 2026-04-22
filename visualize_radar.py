import torch
import cv2
import numpy as np
import pandas as pd
from train_model import CSIMaskDecoder, load_and_prep_dataset

# 1. Load the Model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CSIMaskDecoder().to(device)
model.load_state_dict(torch.load('csi_segmentation_model.pth'))
model.eval() # Set to evaluation mode

# 2. Get the Data (Using your existing loader)
print("Loading data for visualization...")
df = load_and_prep_dataset()

# Calculate the exact same mean/std used in training so the input matches
amp_cols = [f'amp_{i}' for i in range(64)]
raw_amps = df[amp_cols].values.astype(np.float32)
mean = np.mean(raw_amps, axis=0)
std = np.std(raw_amps, axis=0) + 1e-8

print("Starting visualizer... Press 'q' to stop.")

cap = cv2.VideoCapture('ground_truth_640.mp4')
current_frame_idx = -1
video_frame = None

smoothed_mask = np.zeros((64, 64), dtype=np.float32)
alpha = 0.3 # Smoothing factor (0.1 = very smooth/laggy, 0.9 = raw/flickery)

# 3. Playback Loop
with torch.no_grad():
    for idx in range(1000, len(df)):
        row = df.iloc[idx]
        target_frame_idx = int(row['frame_index'])
        
        # Fast-forward video to match the CSI target frame
        while current_frame_idx < target_frame_idx:
            ret, video_frame = cap.read()
            if not ret:
                break
            current_frame_idx += 1
            
        if video_frame is None or not ret:
            print("End of video reached.")
            break
        
        # --- PREDICT ---
        # Normalize input
        x_raw = row[amp_cols].values.astype(np.float32)
        x_norm = (x_raw - mean) / std
        
        # Send to GPU, run model, pull back to CPU
        x_tensor = torch.tensor(x_norm).unsqueeze(0).unsqueeze(0).to(device)
        output = model(x_tensor)
        
        pred_mask = torch.sigmoid(output).squeeze().cpu().numpy()
        
        # 1. Temporal Smoothing (Exponential Moving Average)
        smoothed_mask = (alpha * pred_mask) + ((1 - alpha) * smoothed_mask)
        
        # 2. Thresholding
        binary_mask = (smoothed_mask > 0.4).astype(np.uint8) * 255 # Lower threshold to 0.4
        
        # 3. Morphological Cleaning (Denoising the Blob)
        kernel = np.ones((3,3), np.uint8)
        # "Opening" removes small white dots (noise)
        # "Closing" fills small black holes inside the blob
        clean_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel)
        
        # 4. Colorize and Overlay on Video
        vid_h, vid_w = video_frame.shape[:2]
        # Resize mask to match video dimensions
        display_img = cv2.resize(clean_mask, (vid_w, vid_h), interpolation=cv2.INTER_LINEAR)
        colored_radar = cv2.applyColorMap(display_img, cv2.COLORMAP_HOT)
        
        # Overlay the mask onto the ground truth video
        active_pixels = display_img > 0
        overlay = video_frame.copy()
        
        # Blend the hot colormap where the mask is active
        alpha_blend = 0.6
        if np.any(active_pixels):
            overlay[active_pixels] = cv2.addWeighted(video_frame, 1 - alpha_blend, colored_radar, alpha_blend, 0)[active_pixels]
        
        # Add HUD
        cv2.putText(overlay, f"RF-SENSE | Pkt: {idx} | Vid Frame: {target_frame_idx}", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow('RF-SENSE Overlay', overlay)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()