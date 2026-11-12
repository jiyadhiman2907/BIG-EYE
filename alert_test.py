
import cv2
import time

from src.face_analysis import FaceAnalyzer
from src.behavior_rules import BehaviorRules
from src.voice_alerts import VoiceAlerts


EYE_CLOSED_THRESHOLD = 0.18
MOUTH_OPEN_THRESHOLD = 0.35
ALERT_DISPLAY_SECONDS = 3.0


def draw_region_box(frame, box, label, color):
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

    label_y = max(y1 - 10, 20)

    cv2.putText(
        frame,
        label,
        (x1, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )


def main():
    face_analyzer = FaceAnalyzer()
    behavior_rules = BehaviorRules()
    voice_alerts = VoiceAlerts()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not access the webcam.")
        face_analyzer.close()
        voice_alerts.close()
        return

    active_alerts = {}

    print("BIG EYE alert test started.")
    print("Press Q to quit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            now = time.monotonic()

            face_data = face_analyzer.analyze(frame)
            alerts = behavior_rules.update(face_data, now)

            # New alerts take priority and interrupt the current audio.
            # If both trigger in one frame, the last alert takes priority.
            for alert in alerts:
                active_alerts[alert] = now + ALERT_DISPLAY_SECONDS
                voice_alerts.play_alert(alert)

            voice_alerts.update()

            # Expire warning messages after their display duration.
            active_alerts = {
                alert: expiry
                for alert, expiry in active_alerts.items()
                if now < expiry
            }

            height, width = frame.shape[:2]

            if face_data["face_detected"]:
                eye_ratio = face_data["eye_closure"]
                mouth_ratio = face_data["mouth_opening"]

                cv2.putText(
                    frame,
                    f"Eye ratio: {eye_ratio:.3f}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f"Mouth ratio: {mouth_ratio:.3f}",
                    (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )

                # Highlight the eye region when the eye ratio is low.
                if eye_ratio < EYE_CLOSED_THRESHOLD:
                    draw_region_box(
                        frame,
                        face_data["eye_box"],
                        "POSSIBLE EYE CLOSURE",
                        (0, 0, 255),
                    )

                # Highlight the mouth region when the mouth is open.
                if mouth_ratio > MOUTH_OPEN_THRESHOLD:
                    draw_region_box(
                        frame,
                        face_data["mouth_box"],
                        "POSSIBLE YAWN",
                        (0, 165, 255),
                    )

                status = "Face detected"

            else:
                status = "No face detected"

            cv2.putText(
                frame,
                status,
                (15, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            # Display warning banners.
            for index, alert in enumerate(active_alerts):
                if alert == "possible_prolonged_eye_closure":
                    message = "WARNING: POSSIBLE PROLONGED EYE CLOSURE"
                elif alert == "possible_yawn":
                    message = "WARNING: POSSIBLE YAWN"
                else:
                    message = f"WARNING: {alert}"

                box_y = 90 + index * 60
                box_height = 45

                cv2.rectangle(
                    frame,
                    (10, box_y),
                    (width - 10, box_y + box_height),
                    (0, 0, 200),
                    -1,
                )

                cv2.putText(
                    frame,
                    message,
                    (20, box_y + 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("BIG EYE - Alert Integration Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        voice_alerts.close()
        face_analyzer.close()
        print("BIG EYE test stopped.")


if __name__ == "__main__":
    main()
