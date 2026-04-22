# WiFi CSI Human Positioning System

> **Note:** This project is still under work and serves as a fun experiment. The live inference results may appear very inaccurate. Using WiFi waves to detect the position of a human being in a room can vary dramatically if your environment is not under perfect conditions. Factors ranging from other devices interfering in the house to even the humidity can change results.

## Theory
WiFi waves interact with objects in their environment. Because human bodies are composed largely of water, they significantly reflect and absorb these RF (Radio Frequency) signals, causing noticeable changes in the Channel State Information (CSI) data received by a device. 

By analyzing the disruptions and interference patterns in this CSI data, we can train a neural network to predict where a person is located in a room. To achieve this, we collect synchronized webcam footage of a person walking around a room alongside the raw CSI data. We use a computer vision segmentation model on the video to generate our "ground truth" (the exact shape and physical position of the person). The model then learns to map the RF interference patterns from the CSI data directly to the physical position of the person in the room.

## Hardware Setup
- **ESP32 CSI Receiver** (e.g., ESP32-C3 Xiao, preferably with an antenna)
- **Webcam**
- **Laptop or secondary device** to run the packet sender script
- **Router**

## Usage & Workflow

1. **Flash the ESP32:** 
   Use PlatformIO to flash and upload `main.cpp` (using the provided `platformio.ini`) to your ESP32 device.

2. **Physical Placement:**
   - Place the ESP32 in the line of sight of your router, on the opposite side of the room.
   - Set up the webcam in the room to capture the area where you will be moving.
   - Place a laptop (or another device) running `tools/packet_sender.py` on the opposite side of the receiver (ESP32). **VERY IMPORTANT:** Make sure to replace `UDP_IP` in the packet sender script with your router's gateway IP.

3. **Data Collection (`collect_data.py`):**
   Run the data collection script. It connects to both the webcam and the ESP32 CSI receiver.
   - 10 seconds after starting the script, a white flash will fill the screen. Ensure the camera sees this flash (this is used for syncing).
   - Walk around the room for about 10-15 minutes to gather a good starting dataset. 
   - **Crucial:** Ensure you are the only one in the room (multiple people cause complex, nasty interference patterns).
   - Do not carry other WiFi/Bluetooth active devices on you, as they cause interference.
   - Leave the room entirely for 1-2 minutes during the collection to capture empty room baseline data.
   - Press `q` to stop the script when done.

4. **Syncing the Data:**
   Review the recorded video (you can use a tool like `mpv` to view it frame-by-frame) and find the exact frame index where the white flash starts. The webcam has a slight delay compared to the CSI data, so this step ensures everything is perfectly synchronized.

5. **Calculate Time Delta:**
   Run the time delta script using the frame number you found in the previous step:
   ```bash
   python calculate_time_delta.py <frame_number>
   ```

6. **Downscale the Video:**
   Run the `downscale.sh` script on the recorded video to reduce the resolution. This prepares it for the computer vision model and speeds up processing.

7. **Segmentation Inference:**
   Run the `segmentation_infer.py` script on the downscaled video. This creates all the ground truth segmentation data for your position in each frame. A CUDA-enabled GPU is highly recommended here, though a CPU will work (it will just take much longer).

8. **Convert Video Format:**
   Once the segmentation inference is done, run the `convert_avi_to_mp4.py` python script to properly convert the output into a standard MP4 file.

9. **Model Training:**
   Run the `train_model.py` script. It will process the synced data and train the neural network. Once complete, it will generate a `training_stats.txt` file and save the best weights as `best_csi_segmentation_model.pth`.

10. **Visualize Training Data (Optional):**
   You can run `visualize_radar.py` to see the model's predictions overlaid on the recorded video file. *Note: This will appear much more accurate than a real-world test because it is a perfect environment (and it is evaluating on the exact same data used to train it).*

11. **Live Real-time Inference:**
   Plug in the webcam and ESP32 again and run `run_inference.py`. 
   - The script will take an ambient noise sample for the first 3 seconds to try and normalize the RF levels in the room.
   - It will then overlay the live CSI-based prediction over the current camera feed in real-time.
   - Again, make sure you are the only person in the room during this test.
