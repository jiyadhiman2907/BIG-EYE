
from pathlib import Path

from ultralytics import YOLO


class BigEyeDetector:
    def __init__(self, model_name=None, confidence=0.35):
        print("Loading BIG EYE custom phone detector...")

        if model_name is None:
            project_root = Path(__file__).resolve().parents[1]
            model_name = (
                project_root
                / "runs"
                / "detect"
                / "runs"
                / "big_eye"
                / "phone_detector_v3"
                / "weights"
                / "best.pt"
            )

        self.model = YOLO(str(model_name))
        self.confidence = confidence

        print("Phone detector loaded successfully!")
        print("Model classes:", self.model.names)

        if "phone" not in self.model.names.values():
            raise ValueError(
                "The loaded model does not contain a 'phone' class."
            )

    def detect(self, frame):
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=0.50,
            verbose=False
        )

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0])
                label = self.model.names[class_id]

                if label != "phone":
                    continue

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                detections.append({
                    "label": "phone",
                    "confidence": float(box.conf[0]),
                    "box": (x1, y1, x2, y2)
                })

        return detections
