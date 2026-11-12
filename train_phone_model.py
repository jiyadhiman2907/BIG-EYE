from ultralytics import YOLO
from pathlib import Path
import torch

DATASET_PATH = Path("datasets/cellphone_clean/data.yaml")

MODEL_NAME = "runs/detect/runs/big_eye/phone_detector_v2/weights/best.pt"
EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 8

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset configuration not found: {DATASET_PATH}")

device = "mps" if torch.backends.mps.is_available() else "cpu"

print("BIG EYE - Phone Detector V2 Training")
print("------------------------------------")
print(f"Dataset: {DATASET_PATH}")
print(f"Device: {device}")
print(f"Epochs: {EPOCHS}")
print(f"Image size: {IMAGE_SIZE}")

model = YOLO(MODEL_NAME)

results = model.train(
    data=str(DATASET_PATH),
    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    device=device,
    workers=2,
    project="runs/big_eye",
    name="phone_detector_v3",
    patience=10,
    save=True,
    plots=True,
    verbose=True
)

print("\nTraining completed!")
print("Best model: runs/big_eye/phone_detector_v3/weights/best.pt")