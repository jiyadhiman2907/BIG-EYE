
from ultralytics import YOLO


class BigEyeTracker:
    def __init__(self, model_name="yolo26s.pt"):
        print("Loading BIG EYE tracking model...")
        self.model = YOLO(model_name)
        print("Tracking model ready!")

    def track(self, frame):
        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.55,
            iou=0.50,
            verbose=False
        )

        tracked_objects = []

        for result in results:
            if result.boxes is None or result.boxes.id is None:
                continue

            boxes = result.boxes
            track_ids = boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, track_ids):
                class_id = int(box.cls[0])

                # COCO class 0 = person
                # COCO class 67 = cell phone
                if class_id not in (0, 67):
                    continue

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                tracked_objects.append({
                    "id": track_id,
                    "label": self.model.names[class_id],
                    "confidence": float(box.conf[0]),
                    "box": (x1, y1, x2, y2)
                })

        return tracked_objects
