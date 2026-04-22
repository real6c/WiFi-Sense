import argparse
import pandas as pd
import sys

def calculate_time_delta(flash_frame_index):
    print(f"Looking for frame {flash_frame_index} in frame_timestamps.csv...")
    try:
        frames_df = pd.read_csv('frame_timestamps.csv')
    except FileNotFoundError:
        print("Error: frame_timestamps.csv not found.")
        sys.exit(1)
        
    # Find the row where frame_index == flash_frame_index
    frame_row = frames_df[frames_df['frame_index'] == flash_frame_index]
    if frame_row.empty:
        print(f"Error: Frame {flash_frame_index} not found in frame_timestamps.csv")
        sys.exit(1)
        
    trigger_time = float(frame_row['timestamp'].iloc[0])
    
    print("Searching for 'SYNC_FLASH' in csi_data.csv...")
    capture_time = None
    try:
        # Read line by line since the CSV contains mixed types and can be large
        with open('csi_data.csv', 'r') as f:
            for line in f:
                if 'SYNC_FLASH' in line:
                    # The timestamp is the first column
                    capture_time = float(line.split(',')[0])
                    break
    except FileNotFoundError:
        print("Error: csi_data.csv not found.")
        sys.exit(1)
                
    if capture_time is None:
        print("Error: 'SYNC_FLASH' not found in csi_data.csv")
        sys.exit(1)
        
    print("Writing results to time_delta.txt...")
    # Write to time_delta.txt
    with open('time_delta.txt', 'w') as f:
        f.write(f"TRIGGER={trigger_time}\n")
        f.write(f"CAPTURE={capture_time}\n")
        
    print(f"Successfully updated time_delta.txt:")
    print(f"TRIGGER = {trigger_time}")
    print(f"CAPTURE = {capture_time}")
    print(f"Latency offset (CAPTURE - TRIGGER) = {capture_time - trigger_time:.4f} seconds")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Calculate time delta from the flash frame index")
    parser.add_argument('frame', type=int, help='The frame index where the flash starts (e.g., 256)')
    args = parser.parse_args()
    
    calculate_time_delta(args.frame)
