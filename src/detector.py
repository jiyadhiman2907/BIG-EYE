
from ultralytics import YOLO


class BigEyeDetector:
    def __init__(self, model_name="yolo26n.pt"):
        print("Loading BIG EYE object detection model...")
        self.model = YOLO(model_name)
        print("Model loaded successfully!")

    def detect(self, frame):
        results = self.model.predict(
            source=frame,
            conf=0.35,
            verbose=False
        )

        detections = []

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                label = self.model.names[class_id]
                confidence = float(box.conf[0])

                # COCO class 0 = person, class 67 = cell phone
                if class_id in (0, 67):
                    x1, y1, x2, y2 = map(
                        int, box.xyxy[0].tolist()
                    )

                    detections.append({
                        "label": label,
                        "confidence": confidence,
                        "box": (x1, y1, x2, y2)
                    })

        return detections
