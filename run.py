from ultralytics import YOLO

# 1. Load your custom trained model
# Make sure "yolov8s_playing_cards.pt" is in the same folder as this script
model = YOLO("yolov8s_playing_cards.pt") 

# 2. Run inference on the webcam
# source="0"  -> Specifies the default webcam
# show=True   -> Opens a window to display the video with bounding boxes
# conf=0.5    -> (Optional) Only shows detections with 50% confidence or higher
# stream=True -> (Optional) Recommended for live video to manage memory efficiently
results = model.predict(source="0", show=True, conf=0.5)

print("Webcam inference started. Press 'q' or 'Esc' in the video window to stop.")
