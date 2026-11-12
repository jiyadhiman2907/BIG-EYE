
import streamlit as st
import av
import cv2

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
)

from src.tracker import BigEyeTracker


st.set_page_config(
    page_title="BIG EYE | AI Monitoring",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


class CameraProcessor(VideoProcessorBase):

    def __init__(self):
        self.tracker = BigEyeTracker()

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        tracked_objects = self.tracker.track(image)

        for item in tracked_objects:
            x1, y1, x2, y2 = item["box"]

            label = item["label"]
            track_id = item["id"]
            confidence = item["confidence"]

            if label == "person":
                color = (0, 255, 0)
            else:
                color = (0, 165, 255)

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            display_label = (
                f"{label} | ID: {track_id} | "
                f"{confidence:.2f}"
            )

            cv2.putText(
                image,
                display_label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


st.title("👁️ BIG EYE")
st.subheader("AI-Powered Behaviour Monitoring System")

st.markdown(
    "Monitor observable behaviour during study sessions using computer vision and AI."
)

st.divider()

with st.sidebar:
    st.title("BIG EYE")
    st.caption("Monitoring Control")
    st.success("System Ready")

    st.markdown("### Detection Modules")
    st.write("👤 Person Detection")
    st.write("📱 Mobile Phone Detection")
    st.write("🔢 ByteTrack Tracking")

st.header("Monitoring Dashboard")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Monitoring Status", "Live")

with col2:
    st.metric("Detection System", "YOLO")

with col3:
    st.metric("Tracking System", "ByteTrack")

st.divider()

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

    st.write("👤 Person Detection: Ready")
    st.write("📱 Phone Detection: Ready")
    st.write("🔢 Object Tracking: Ready")

    st.divider()

    st.subheader("Behaviour Monitoring")
    st.write("👁️ Eye Closure: Pending")
    st.write("🥱 Possible Yawning: Pending")
    st.write("↔️ Head Direction: Pending")

st.divider()

st.subheader("Recent Alerts")
st.info("No alerts recorded yet.")

st.caption("BIG EYE | Local AI Behaviour Monitoring")
