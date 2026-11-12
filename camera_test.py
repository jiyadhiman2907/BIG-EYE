
import cv2
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from tracker import BigEyeTracker
from person_selection import PersonSelector


selected_person = None


def handle_mouse(event, x, y, flags, param):
    global selected_person

    if event == cv2.EVENT_LBUTTONDOWN:
        for person in param:
            x1, y1, x2, y2 = person["box"]

            if x1 <= x <= x2 and y1 <= y <= y2:
                selected_person = person["id"]
                print(f"Selected Person ID: {selected_person}")
                break


def main():
    global selected_person

    tracker = BigEyeTracker()
    selector = PersonSelector()
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not access the webcam.")
        return

    window_name = "BIG EYE - Select Your Person"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, handle_mouse, [])

    print("Click a person's box to select them.")
    print("Press R to reset selection, Q to quit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            objects = tracker.track(frame)
            people = selector.get_available_people(objects)

            cv2.setMouseCallback(
                window_name, handle_mouse, people
            )

            if selected_person is not None:
                selector.select_person(selected_person)

            target = selector.get_selected_person(objects)

            for item in objects:
                x1, y1, x2, y2 = item["box"]
                track_id = item["id"]
                label = item["label"]
                confidence = item["confidence"]

                is_target = (
                    label == "person"
                    and track_id == selected_person
                )

                color = (0, 255, 0) if is_target else (255, 180, 0)

                cv2.rectangle(
                    frame, (x1, y1), (x2, y2), color, 2
                )

                text = f"ID {track_id} | {label} {confidence:.2f}"

                if is_target:
                    text = "SELECTED | " + text

                cv2.putText(
                    frame,
                    text,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2
                )

            status = (
                f"Monitoring Person ID {selected_person}"
                if target is not None
                else "Click a person to select"
            )

            cv2.putText(
                frame, status, (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 255), 2
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("r"):
                selected_person = None
                selector.clear_selection()

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
