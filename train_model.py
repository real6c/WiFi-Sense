import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import json
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split

###---### DATA PREPROCESSING ###---###

def load_and_prep_dataset():
    # 1. Parse the Latency dynamically from time_delta.txt
    print("Calculating hardware latency...")
    with open('time_delta.txt', 'r') as f:
        lines = f.readlines()
        trigger_time = float(lines[0].split('=')[1].strip())
        capture_time = float(lines[1].split('=')[1].strip())
        
    latency_sec = capture_time - trigger_time
    print(f"--> Webcam latency offset: {latency_sec:.4f} seconds")

    # 2. Load the raw CSVs
    print("Loading datasets...")
    csi_df = pd.read_csv('csi_data.csv', low_memory=False)
    # Clean out any non-numeric markers like 'SYNC_FLASH'
    csi_df = csi_df[pd.to_numeric(csi_df['s0'], errors='coerce').notnull()]
    
    csi_cols = [f's{i}' for i in range(128)]
    csi_df[csi_cols] = csi_df[csi_cols].astype(float)
    
    frames_df = pd.read_csv('frame_timestamps.csv')
    seg_df = pd.read_csv('segmentation_labels.csv')

    # 3. Apply the Time Shift
    # We shift the camera timestamps BACK in time to match reality
    frames_df['shifted_timestamp'] = frames_df['timestamp'] - latency_sec

    # 4. Merge Video Metadata (Timestamps + Polygons)
    video_meta_df = pd.merge(frames_df, seg_df, on='frame_index', how='inner')

    # 5. Process CSI Amplitude (128 Subcarriers -> 64 Amplitudes)
    print("Computing CSI amplitudes...")
    csi_cols = [f's{i}' for i in range(128)]
    raw_csi = csi_df[csi_cols].values
    
    # Reshape to (N, 64, 2) to pair Real and Imaginary values
    reshaped_csi = raw_csi.reshape(-1, 64, 2)
    amplitudes = np.sqrt(np.sum(reshaped_csi**2, axis=2))

    # Rebuild the CSI DataFrame with the clean features
    amp_cols = [f'amp_{i}' for i in range(64)]
    clean_csi_df = pd.DataFrame(amplitudes, columns=amp_cols)
    clean_csi_df['timestamp'] = csi_df['timestamp'].values

    # 6. The Master Merge (Sensor Fusion)
    print("Aligning RF data with visual ground truth...")
    # pandas merge_asof requires sorted timelines
    clean_csi_df = clean_csi_df.sort_values('timestamp')
    video_meta_df = video_meta_df.sort_values('shifted_timestamp')

    # Snap every CSI packet to the nearest time-corrected video frame
    master_df = pd.merge_asof(
        clean_csi_df, 
        video_meta_df, 
        left_on='timestamp', 
        right_on='shifted_timestamp', 
        direction='nearest'
    )

    # 7. Final Cleanup
    # Drop any CSI packets that happened before the camera started or after it stopped
    master_df = master_df.dropna(subset=['polygon']).copy()

    # Convert the stringified JSON polygons back into actual Python lists
    master_df['polygon'] = master_df['polygon'].apply(json.loads)

    print(f"ETL Complete. Master dataset shape: {master_df.shape}")
    return master_df

class CSISegmentationDataset(Dataset):
    def __init__(self, dataframe, mask_size=64):
        # Reset index in case of dropped rows during ETL
        self.df = dataframe.reset_index(drop=True)
        self.mask_size = mask_size
        self.amp_cols = [f'amp_{i}' for i in range(64)]
        
        # Calculate global mean and std for CSI normalization
        raw_amps = self.df[self.amp_cols].values.astype(np.float32)
        self.mean = np.mean(raw_amps, axis=0)
        self.std = np.std(raw_amps, axis=0) + 1e-8 # Prevent division by zero

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # --- 1. PREP THE INPUT (CSI Amplitudes) ---
        raw_x = row[self.amp_cols].values.astype(np.float32)
        # Z-score normalization (crucial for stable training)
        norm_x = (raw_x - self.mean) / self.std
        # PyTorch Conv1D expects shape (Channels, Length)
        x_tensor = torch.tensor(norm_x).unsqueeze(0) 

        # --- 2. PREP THE TARGET (2D Segmentation Mask) ---
        polygon_norm = np.array(row['polygon']) 
        
        # Scale the 0.0-1.0 YOLO coordinates up to our 64x64 grid
        polygon_scaled = (polygon_norm * self.mask_size).astype(np.int32)
        
        # Create a blank image and fill the polygon shape with 1.0
        mask = np.zeros((self.mask_size, self.mask_size), dtype=np.float32)
        cv2.fillPoly(mask, [polygon_scaled], 1.0)
        
        # Shape (1, mask_size, mask_size)
        y_tensor = torch.tensor(mask).unsqueeze(0) 

        return x_tensor, y_tensor

###---### TRAINING ###---###
# --- 1. THE NEURAL NETWORK ---
class CSIMaskDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        
        # ENCODER: Compress the 64 1D subcarriers into rich features
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2), # Shape becomes [B, 16, 32]
            
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2)  # Shape becomes [B, 32, 16]
        )

        # BRIDGE: Map RF features to Spatial features
        self.fc = nn.Sequential(
            nn.Linear(32 * 16, 1024),
            nn.ReLU(),
            nn.Dropout(0.2), # Prevent overfitting
            nn.Linear(1024, 64 * 8 * 8), # Expand to a 2D starting grid
            nn.ReLU()
        )

        # DECODER: Upscale the features into a 64x64 mask
        self.decoder = nn.Sequential(
            # Start with shape [B, 64, 8, 8]
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), 
            nn.BatchNorm2d(32),
            nn.ReLU(), # Shape becomes [B, 32, 16, 16]
            
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(), # Shape becomes [B, 16, 32, 32]
            
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1)
            # Shape becomes [B, 1, 64, 64]
            # No Sigmoid activation here; BCEWithLogitsLoss handles it automatically
        )

    def forward(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)          # Flatten
        x = self.fc(x)
        x = x.view(x.size(0), 64, 8, 8)    # Reshape to 2D
        x = self.decoder(x)
        return x

def main():
    # Run it
    dataset = load_and_prep_dataset()

    # --- Test the Loader ---
    # Pass the dataset you built in the previous script
    train_data = CSISegmentationDataset(dataset, mask_size=64)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

    # Verify the shapes
    sample_x, sample_y = next(iter(train_loader))
    print(f"Input Shape: {sample_x.shape}")   # Should be [32, 1, 64]
    print(f"Target Shape: {sample_y.shape}")  # Should be [32, 1, 64, 64]
    ###---### DATA PREPROCESSING ###---###

    # --- 2. TRAINING SETUP ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nTargeting Device: {device}")

    model = CSIMaskDecoder().to(device)

    # We use BCEWithLogitsLoss because our target is a binary mask (0 or 1)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001)

    # Split dataset: 80% Training, 20% Validation
    train_size = int(0.8 * len(train_data))
    val_size = len(train_data) - train_size
    train_subset, val_subset = random_split(train_data, [train_size, val_size])

    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=64, shuffle=False)

    # --- 3. THE TRAINING LOOP ---
    epochs = 30
    best_val_loss = float('inf')

    print(f"Starting Training: {train_size} Train | {val_size} Val")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        # Validation step
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_csi_segmentation_model.pth')
            print("--> Saved new best model!")
        
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    # Save the trained weights
    torch.save(model.state_dict(), 'csi_segmentation_model.pth')
    print("Training Complete. Model saved to 'csi_segmentation_model.pth'")

    with open('training_stats.txt', 'w') as f:
        f.write(f"TRAIN_MEAN = np.array({train_data.mean.tolist()})\n")
        f.write(f"TRAIN_STD = np.array({train_data.std.tolist()})\n")
    print("Saved training stats to 'training_stats.txt'")

if __name__ == '__main__':
    main()