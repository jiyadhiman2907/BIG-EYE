
import cv2
import time

from src.face_analysis import FaceAnalyzer
from src.behavior_rules import BehaviorRules
from src.voice_alerts import VoiceAlerts


def draw_box(frame, box, label, color):
    if box is None:
        return

    x1, y1, x2, y2 = box

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2,
    )

    cv2.putText(
        frame,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )


def main():
    analyzer = FaceAnalyzer()
    rules = BehaviorRules()
    voice = VoiceAlerts()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not access webcam.")
        analyzer.close()
        voice.close()
        return

    print("BIG EYE diagnostic and audio test started.")
    print("Press Q to quit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                break

            now = time.monotonic()

            data = analyzer.analyze(frame)
            alerts = rules.update(data, now)

            # Play voice alerts when a threshold is reached.
            for alert in alerts:
                voice.play_alert(alert)

            voice.update()

            if data["face_detected"]:
                eye = data["eye_closure"]
                mouth = data["mouth_opening"]
                yaw = data["head_yaw_degrees"]

                cv2.putText(
                    frame,
                    f"Eye ratio: {eye}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f"Mouth ratio: {mouth}",
                    (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f"Head yaw: {yaw}",
                    (15, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                if eye < 0.18:
                    draw_box(
                        frame,
                        data["eye_box"],
                        "POSSIBLE EYE CLOSURE",
                        (0, 0, 255),
                    )

                if mouth > 0.35:
                    draw_box(
                        frame,
                        data["mouth_box"],
                        "POSSIBLE YAWN",
                        (0, 165, 255),
                    )

                cv2.putText(
                    frame,
                    f"Head direction: {data['head_direction']}",
                    (15, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                for index, alert in enumerate(alerts):
                    cv2.putText(
                        frame,
                        f"VOICE ALERT: {alert}",
                        (15, 160 + index * 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

            else:
                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow(
                "BIG EYE - Diagnostic and Audio Test",
                frame,
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        voice.close()
        analyzer.close()


if __name__ == "__main__":
    main()
