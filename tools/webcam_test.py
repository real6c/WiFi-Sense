import cv2
import sys

def main():
    # Allow passing camera index via command line, default to 0
    camera_index = 6
    if len(sys.argv) > 1:
        try:
            camera_index = int(sys.argv[1])
        except ValueError:
            print("Error: Camera index must be an integer.")
            return

    print(f"Attempting to open camera at index {camera_index}...")
    
    # Use V4L2 explicitly to avoid freezing issues with some USB/uvc_gadget cameras
    cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    
    if not cap.isOpened():
        print(f"Error: Could not open webcam at index {camera_index}.")
        return
    
    # Try MJPG first, as 1920x1080 in YUYV often exceeds USB bandwidth and causes timeouts
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    
    # Explicitly set width and height for uvc_gadget
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    
    # Read back actual resolution and format
    actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    if fourcc != 0 and fourcc != -1:
        fourcc_str = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
    else:
        fourcc_str = "Unknown"
        
    print(f"Negotiated Resolution: {actual_w}x{actual_h}")
    print(f"Negotiated Format: {fourcc_str}")

    print("Camera opened successfully! Press 'q' to quit.")
    
    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Failed to capture image. The camera might have disconnected or isn't sending frames.")
            break
            
        # Display the resulting frame
        cv2.imshow('Webcam Test', frame)
        
        # Press 'q' on keyboard to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    # When everything done, release the capture
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()