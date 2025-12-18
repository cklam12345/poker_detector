import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics import YOLO

# Allow PyTorch 2.6+ to load the YOLO model classes
torch.serialization.add_safe_globals([DetectionModel])

# Now load your model as usual
model = YOLO("yolov8s_playing_cards.pt")

# Run inference on webcam
results = model.predict(source="0", show=True, conf=0.5)
