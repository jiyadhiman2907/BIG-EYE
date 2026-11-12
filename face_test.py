
import cv2
from src.face_analysis import FaceAnalyzer


def main():
    analyzer = FaceAnalyzer()
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not access webcam.")
        analyzer.close()
        return

    print("Keep your face visible in the camera window.")
    print("Press Q to quit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            result = analyzer.analyze(frame)

            if result["face_detected"]:
                status = (
                    f"Face detected | "
                    f"Eye ratio: {result['eye_closure']:.3f} | "
                    f"Mouth ratio: {result['mouth_opening']:.3f}"
                )
                color = (0, 255, 0)
            else:
                status = "No face detected - adjust position or lighting"
                color = (0, 0, 255)

            cv2.putText(
                frame,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

            cv2.imshow("BIG EYE - Face Analysis Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        analyzer.close()


if __name__ == "__main__":
    main()
