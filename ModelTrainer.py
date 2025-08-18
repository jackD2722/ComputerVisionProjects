from ultralytics import YOLO
import torch

# Pick device: MPS if available, else CPU
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

# Load YOLOv8 model for instance segmentation
model = YOLO("yolov8n-seg.pt")  # Nano model for segmentation + detection

# Train with optimized settings
model.train(
    data="SinkItems.v2i.yolov8/data.yaml",
    epochs=40,  # Suitable for instance segmentation
    imgsz=640,  # Standard size, reduce to 416 if memory issues
    batch=4,  # Conservative for M1 chip (8 GB memory)
    device=device,
    name="SinkItems_yolov8_seg",
    patience=10,  # Early stopping after 10 epochs of no improvement
    lr0=0.001,  # Lower learning rate for small dataset
    augment=True,  # Enable augmentations (flips, rotations, mosaic)
    save_period=5,  # Save checkpoints every 5 epochs
    project="runs/segment",  # Save directory
    verbose=True,  # Detailed logging for F1-confidence curves
    cos_lr=True,  # Cosine learning rate scheduler for better convergence
    mosaic=0.9,  # High mosaic augmentation for small dataset
    mixup=0.1  # Add mixup augmentation for diversity
)