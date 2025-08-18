import cv2
from ultralytics import YOLO
import supervision as sv
import numpy as np

# Load fine-tuned model
model = YOLO("kitchen_sink_yolov8n.pt")

# Initialize Supervision annotator
mask_annotator = sv.MaskAnnotator()

# Initialize webcam (cross-platform compatible)
video = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION if cv2.__version__.startswith('4') else cv2.CAP_ANY)
if not video.isOpened():
    print("Error: Could not open webcam")
    exit()

# Set resolution for performance
video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = video.read()
    if not ret:
        print("Error: Failed to capture frame")
        break

    # Run inference
    results = model(frame, imgsz=640, conf=0.5, iou=0.5)[0]

    # Convert results to Supervision Detections
    detections = sv.Detections.from_ultralytics(results)

    # Annotate frame with segmentation masks
    annotated_frame = mask_annotator.annotate(scene=frame, detections=detections)

    # Display class labels and confidence scores
    for det in detections:
        if det["class_name"] is not None:
            x1, y1, x2, y2 = det.xyxy.astype(int)[0]
            class_name = det["class_name"]
            confidence = det.confidence[0]
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(
                annotated_frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    # Display the frame
    cv2.imshow("Kitchen Sink Segmentation", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
video.release()
cv2.destroyAllWindows()