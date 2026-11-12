from ultralytics import YOLO
import cv2

MODEL_PATH = "runs/detect/runs/big_eye/phone_detector_v2/weights/best.pt"

print("Loading BIG EYE custom phone detector V2...")
model = YOLO(MODEL_PATH)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

print("Camera started. Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read camera frame.")
        break

    results = model.predict(
        source=frame,
        conf=0.70,
        verbose=False
    )

    annotated_frame = results[0].plot()

    cv2.imshow("BIG EYE - Phone Detection V2", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()