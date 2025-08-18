from ultralytics import YOLO
from PIL import Image

# Path to your trained YOLOv8 segmentation model
model_path = "runs/segment/SinkItems_yolov8_seg/weights/best.pt"  # Change to your model path

# Load the model
model = YOLO(model_path)

# Path to the image you want to segment
image_path = "TestImages/IMG_5243.jpeg"

# Run segmentation
results = model.predict(
    source=image_path,
    imgsz=640,
    conf=0.35,  # lower threshold
    save=False,
    show=False
)


# Save the first result’s annotated image
for result in results:
    annotated_img = result.plot()  # Numpy array (BGR)
    # Convert BGR (OpenCV) to RGB for saving with PIL
    annotated_img_rgb = annotated_img[:, :, ::-1]
    Image.fromarray(annotated_img_rgb).save("annotated_image.jpg")

print("Annotated image saved as annotated_image.jpg")
