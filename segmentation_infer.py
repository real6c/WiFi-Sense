import pandas as pd
import json
import torch
from ultralytics import YOLO

# 1. CUDA Sanity Check
if not torch.cuda.is_available():
    print("WARNING: PyTorch cannot see your GPU. Check your CUDA installation!")
else:
    print(f"CUDA Active: Utilizing {torch.cuda.get_device_name(0)}")

# 2. Load the Model directly to the GPU memory
model = YOLO('yolov8x-seg.pt')

# 3. Run GPU Inference
# device=0 forces the computation to your 3090
results = model.track(
    source='ground_truth_640.mp4', 
    save=True, 
    stream=True, 
    classes=[0], 
    project='output', 
    name='seg_render',
    device=0  # <-- The CUDA override
)

segmentation_data = []

print("Running hardware-accelerated inference...")
for frame_idx, r in enumerate(results):
    if r.masks is not None and len(r.masks) > 0:
        
        # Grab the mask for the first person detected
        polygon_coords = r.masks.xyn[0].tolist() 
        
        segmentation_data.append({
            'frame_index': frame_idx,
            'polygon': json.dumps(polygon_coords)
        })

# 4. Save to CSV
df = pd.DataFrame(segmentation_data)
df.to_csv('segmentation_labels.csv', index=False)
print(f"Done. Saved {len(df)} frames of GPU-processed segmentation data.")