
import time

import streamlit as st
import av
import cv2

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
)

from src.tracker import BigEyeTracker
from src.detector import BigEyeDetector
from src.person_selection import PersonSelector
from src.phone_association import PhoneAssociation
from src.face_analysis import FaceAnalyzer
from src.behavior_rules import BehaviorRules
from src.voice_alerts import VoiceAlerts
from src.monitoring_state import monitoring_state


st.set_page_config(
    page_title="BIG EYE | AI Monitoring",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


def draw_box(frame, box, label, color):
    if box is None:
        return

    x1, y1, x2, y2 = box

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    cv2.putText(
        frame,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )


class CameraProcessor(VideoProcessorBase):

    def __init__(self):
        print("Initializing BIG EYE camera processor...")

        self.tracker = BigEyeTracker()
        self.phone_detector = BigEyeDetector()
        self.person_selector = PersonSelector()
        self.phone_association = PhoneAssociation()

        self.face_analyzer = FaceAnalyzer()
        self.behavior_rules = BehaviorRules()
        self.voice_alerts = VoiceAlerts()

        self.selected_person_id = None

        monitoring_state.update(
            selected_person_id=None,
            total_phones=0,
            associated_phones=0,
            other_phones=0,
            face_detected=False,
            eye_status="Unknown",
            mouth_status="Unknown",
            head_direction="Unknown",
            head_yaw_degrees=None,
        )

        print("BIG EYE camera processor ready!")

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        height, width = image.shape[:2]

        # Step 1: Track people using YOLO26s and ByteTrack.
        tracked_objects = self.tracker.track(image)

        people = [
            item for item in tracked_objects
            if item["label"] == "person"
        ]

        # Step 2: Automatically select the person to monitor.
        selected_person = (
            self.person_selector.get_selected_person(people)
        )

        if selected_person is not None:
            self.selected_person_id = selected_person["id"]
        else:
            self.selected_person_id = None

        # Step 3: Detect phones using custom Phone Detector V3.
        phone_detections = self.phone_detector.detect(image)

        # Step 4: Associate phones with the selected person.
        associated_phones, other_phones = (
            self.phone_association.associate(
                phone_detections,
                selected_person
            )
        )

        # Step 5: Analyse only the selected person's face.
        face_data = {
            "face_detected": False,
            "eye_closure": None,
            "mouth_opening": None,
            "eye_box": None,
            "mouth_box": None,
            "head_yaw_degrees": None,
            "head_direction": None,
        }

        if selected_person is not None:
            x1, y1, x2, y2 = selected_person["box"]

            x1 = max(0, min(width, x1))
            y1 = max(0, min(height, y1))
            x2 = max(0, min(width, x2))
            y2 = max(0, min(height, y2))

            if x2 > x1 and y2 > y1:
                person_crop = image[y1:y2, x1:x2]

                if person_crop.size > 0:
                    face_data = self.face_analyzer.analyze(
                        person_crop
                    )

                    # Convert crop-relative boxes into
                    # original camera-frame coordinates.
                    for box_name in ("eye_box", "mouth_box"):
                        box = face_data.get(box_name)

                        if box is not None:
                            bx1, by1, bx2, by2 = box

                            face_data[box_name] = (
                                bx1 + x1,
                                by1 + y1,
                                bx2 + x1,
                                by2 + y1,
                            )

        # Step 6: Apply behaviour rules.
        alerts = self.behavior_rules.update(
            face_data,
            time.monotonic()
        )

        # Step 7: Play alerts and record them for the dashboard.
        for alert in alerts:
            self.voice_alerts.play_alert(alert)
            monitoring_state.add_alert(alert)

        self.voice_alerts.update()

        # Step 8: Prepare live dashboard values.
        eye_ratio = face_data.get("eye_closure")
        mouth_ratio = face_data.get("mouth_opening")

        if not face_data["face_detected"]:
            eye_status = "Face not detected"
            mouth_status = "Face not detected"
        else:
            if eye_ratio is None:
                eye_status = "Unknown"
            elif eye_ratio < self.behavior_rules.eye_closed_threshold:
                eye_status = "Possible closure"
            else:
                eye_status = "Open / Normal"

            if mouth_ratio is None:
                mouth_status = "Unknown"
            elif mouth_ratio > self.behavior_rules.mouth_open_threshold:
                mouth_status = "Mouth open"
            else:
                mouth_status = "Normal"

        monitoring_state.update(
            selected_person_id=self.selected_person_id,
            total_phones=len(phone_detections),
            associated_phones=len(associated_phones),
            other_phones=len(other_phones),
            face_detected=face_data["face_detected"],
            eye_status=eye_status,
            mouth_status=mouth_status,
            head_direction=(
                face_data.get("head_direction") or "Unknown"
            ),
            head_yaw_degrees=face_data.get("head_yaw_degrees"),
        )

        # Step 9: Draw person bounding boxes.
        for person in people:
            px1, py1, px2, py2 = person["box"]

            track_id = person["id"]
            confidence = person["confidence"]

            is_selected = (
                selected_person is not None
                and track_id == selected_person["id"]
            )

            if is_selected:
                color = (0, 255, 0)
                label = f"MONITORING | Person ID: {track_id}"
            else:
                color = (255, 180, 0)
                label = f"Person ID: {track_id}"

            draw_box(
                image,
                (px1, py1, px2, py2),
                f"{label} | {confidence:.2f}",
                color
            )

        # Step 10: Draw phones associated with selected person.
        for phone in associated_phones:
            draw_box(
                image,
                phone["box"],
                f"PHONE WITH SELECTED PERSON | {phone['confidence']:.2f}",
                (0, 0, 255)
            )

        # Step 11: Draw phones detected elsewhere.
        for phone in other_phones:
            draw_box(
                image,
                phone["box"],
                f"OTHER PHONE | {phone['confidence']:.2f}",
                (0, 165, 255)
            )

        # Step 12: Draw face-analysis boxes and information.
        if selected_person is not None:
            if face_data["face_detected"]:
                draw_box(
                    image,
                    face_data["eye_box"],
                    "EYES",
                    (0, 0, 255)
                )

                draw_box(
                    image,
                    face_data["mouth_box"],
                    "MOUTH",
                    (0, 165, 255)
                )

                eye = face_data["eye_closure"]
                mouth = face_data["mouth_opening"]
                yaw = face_data["head_yaw_degrees"]
                direction = face_data["head_direction"]

                cv2.putText(
                    image,
                    f"Eye ratio: {eye}",
                    (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    image,
                    f"Mouth ratio: {mouth}",
                    (15, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    image,
                    f"Head yaw: {yaw} | Direction: {direction}",
                    (15, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

                if eye < self.behavior_rules.eye_closed_threshold:
                    cv2.putText(
                        image,
                        "POSSIBLE EYE CLOSURE",
                        (15, 155),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

                if mouth > self.behavior_rules.mouth_open_threshold:
                    cv2.putText(
                        image,
                        "POSSIBLE YAWN",
                        (15, 185),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 165, 255),
                        2
                    )

            else:
                cv2.putText(
                    image,
                    "FACE NOT DETECTED",
                    (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2
                )

        # Step 13: Display overall monitoring status.
        if self.selected_person_id is not None:
            status = (
                f"BIG EYE MONITORING PERSON "
                f"ID: {self.selected_person_id}"
            )
        else:
            status = "WAITING FOR PERSON..."

        cv2.putText(
            image,
            status,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )

    def stop(self):
        self.voice_alerts.close()
        self.face_analyzer.close()


@st.fragment(run_every="1s")
def live_dashboard():
    data = monitoring_state.get_data()

    st.subheader("Live Monitoring Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        person_id = data["selected_person_id"]
        st.metric(
            "Selected Person",
            f"ID {person_id}" if person_id is not None else "None"
        )

    with col2:
        st.metric(
            "Phones Detected",
            data["total_phones"]
        )

    with col3:
        st.metric(
            "Associated Phones",
            data["associated_phones"]
        )

    with col4:
        st.metric(
            "Other Phones",
            data["other_phones"]
        )

    st.divider()

    st.subheader("Behaviour Status")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.write("**Face Detection**")
        st.write(
            "Detected" if data["face_detected"]
            else "Not detected"
        )

    with col2:
        st.write("**Eye Status**")
        st.write(data["eye_status"])

    with col3:
        st.write("**Mouth Status**")
        st.write(data["mouth_status"])

    with col4:
        st.write("**Head Direction**")
        direction = data["head_direction"]
        yaw = data["head_yaw_degrees"]

        if yaw is not None:
            st.write(f"{direction} ({yaw}°)")
        else:
            st.write(direction)

    st.divider()

    st.subheader("Recent Voice Alerts")

    alerts = data["recent_alerts"]

    if alerts:
        for alert in alerts:
            alert_name = alert["type"].replace("_", " ").title()

            st.write(
                f"🔔 **{alert_name}** — {alert['time']}"
            )
    else:
        st.info("No voice alerts recorded in this session yet.")


st.title("👁️ BIG EYE")
st.subheader("AI-Powered Behaviour Monitoring System")

st.markdown(
    "Monitor observable behaviour during study sessions "
    "using computer vision and AI."
)

st.divider()

with st.sidebar:
    st.title("BIG EYE")
    st.caption("Monitoring Control")
    st.success("System Ready")

    st.markdown("### Detection Modules")
    st.write("👤 YOLO26s Person Tracking")
    st.write("📱 Custom Phone Detector V3")
    st.write("🔢 ByteTrack Tracking")
    st.write("🎯 Automatic Person Selection")
    st.write("🧠 MediaPipe Face Analysis")
    st.write("📍 Phone-to-Person Association")

st.header("Monitoring Dashboard")

left, right = st.columns([2, 1])

with left:
    st.subheader("Live AI Camera Feed")

    webrtc_ctx = webrtc_streamer(
        key="big-eye-ai-camera",
        video_processor_factory=CameraProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True,
    )

    if webrtc_ctx.state.playing:
        st.success("AI monitoring is running.")
    else:
        st.info("Click START to begin AI monitoring.")

with right:
    st.subheader("Detection Modules")

    st.write("👤 Person Tracking: Active")
    st.write("📱 Custom Phone Detection V3: Active")
    st.write("🔢 ByteTrack: Active")
    st.write("🎯 Automatic Person Selection: Active")
    st.write("📍 Phone Association: Integrated")

    st.divider()

    st.subheader("Behaviour Monitoring")
    st.write("👁️ Eye Closure: Integrated")
    st.write("🥱 Possible Yawning: Integrated")
    st.write("↔️ Head Direction: Integrated")

st.divider()

live_dashboard()

st.divider()

st.caption("BIG EYE | Local AI Behaviour Monitoring")
