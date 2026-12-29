# 👁️ BIG EYE — AI-Powered Behaviour & Focus Monitoring System

**BIG EYE** is a real-time computer vision project designed to monitor individuals through a live webcam feed, track their movements, analyse facial behavioural cues, detect mobile phones, and generate voice alerts for possible signs of drowsiness.

The project combines object detection, multi-object tracking, facial landmark analysis, and an interactive monitoring dashboard into a single AI-powered application.

Built with Python, this project explores how computer vision can be used to develop intelligent, responsive monitoring systems.

---

## 🚀 Features

### 👤 Real-Time Person Detection & Tracking
- Detects people in a live webcam feed.
- Tracks individuals using YOLO26s and ByteTrack.
- Supports individual person selection and tracking.
- Maintains tracking identities across video frames.

### 📱 Mobile Phone Detection & Association
- Uses a custom-trained YOLO object detection model to detect mobile phones.
- Associates detected phones with tracked individuals.
- Enables person-level monitoring of detected objects.

### 👁️ Facial Behaviour Analysis
- Uses MediaPipe Face Landmarker to analyse facial landmarks.
- Monitors eye closure and mouth movement patterns.
- Detects possible prolonged eye closure.
- Identifies possible yawning behaviour.

### 🔊 Voice-Based Alert System
- Generates alerts for detected behavioural patterns.
- Uses custom AI-generated voice clips.
- Plays reminders for possible yawning and prolonged eye closure.
- Implements alert prioritisation and queuing to manage multiple alerts.
- Avoids interrupting ongoing audio playback.

### 📊 Interactive Monitoring Dashboard
- Built using Streamlit.
- Displays live webcam monitoring.
- Integrates person tracking, phone detection, and behavioural analysis.
- Presents detection results and alerts in a unified interface.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image processing and computer vision |
| YOLO26s | Person detection |
| Custom-trained YOLO model | Mobile phone detection |
| ByteTrack | Multi-object tracking |
| MediaPipe Face Landmarker | Facial landmark and behavioural analysis |
| Streamlit | Interactive monitoring dashboard |
| Streamlit-WebRTC | Real-time webcam streaming |
| PyAV | Video frame processing |
| NumPy | Numerical operations |
| macOS `afplay` | Voice alert playback |

---

## ⚙️ How It Works

BIG EYE processes a live video stream through multiple computer vision components.

```mermaid
flowchart TD
    A[Live Webcam Feed] --> B[Video Frame Processing]
    B --> C[YOLO Person Detection]
    C --> D[ByteTrack Person Tracking]
    B --> E[Custom YOLO Phone Detection]
    D --> F[Person Selection & Tracking]
    E --> G[Phone-Person Association]
    F --> H[MediaPipe Facial Landmark Analysis]
    H --> I[Behavioural Cue Detection]
    I --> J{Possible Alert Condition?}
    J -->|Yes| K[Voice Alert Queue]
    K --> L[Audio Playback]
    D --> M[Streamlit Dashboard]
    G --> M
    I --> M
    L --> M
```

The system combines the output of detection, tracking, and facial analysis to provide live monitoring and behaviour-based alerts.

---

## 📂 Project Structure

```text
BIG-EYE/
│
├── assets/
│   └── voice/
│       ├── sleepy.mp3
│       └── wakeup.mp3
│
├── src/
│   └── voice_alerts.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: This is a simplified overview of the main project files. Additional modules and assets may exist in the repository.*

---

## 💻 Installation & Setup

### Prerequisites

- Python 3.12
- Git
- Webcam
- macOS for the current audio playback implementation

### 1. Clone the Repository

```bash
git clone https://github.com/jiyadhiman2907/BIG-EYE.git
cd BIG-EYE
```

### 2. Create a Virtual Environment

```bash
python3.12 -m venv .venv
```

### 3. Activate the Environment

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the BIG EYE dashboard.

---

## ⚙️ Challenges & Development

Developing BIG EYE involved several technical challenges:

- Integrating multiple computer vision models into a single real-time pipeline.
- Maintaining consistent person tracking across video frames.
- Associating detected mobile phones with tracked individuals.
- Processing facial landmarks while maintaining live monitoring performance.
- Designing a voice alert system with prioritisation and queuing.
- Debugging dependencies and configuring the complete environment on macOS.

The project required not only implementing individual components but also ensuring that they worked together as a cohesive application.

---

## 📚 Key Learnings

Through BIG EYE, I gained practical experience in:

- Building end-to-end computer vision applications.
- Real-time video processing and object tracking.
- Custom object detection model integration.
- Facial landmark analysis and behaviour-based detection.
- Designing interactive monitoring dashboards.
- Building event-driven alert systems.
- Debugging complex Python applications.
- Managing project environments and dependencies.
- Version control and project management using Git and GitHub.

---

## 🔮 Future Scope

BIG EYE can be further developed with:

- Session-wise behavioural reports and monitoring analytics.
- Improved detection robustness across different lighting conditions and camera angles.
- Expanded behavioural indicators and configurable alert thresholds.
- Enhanced multi-person monitoring capabilities.
- Better tracking stability and person-object association.
- Potential applications in driver safety, workplace focus assistance, and smart monitoring systems.

---

## ⚠️ Current Limitations

- Behavioural cues are indicators and do not definitively establish a person's mental state or level of attention.
- Detection performance may vary with lighting, camera positioning, and visibility.
- The current audio playback implementation is macOS-specific.
- This is a prototype intended for experimentation and development, not a validated safety-critical monitoring product.

---

## 👩‍💻 Author

**Jiya Dhiman**

B.Tech CSE | AI & Machine Learning

GitHub: [@jiyadhiman2907](https://github.com/jiyadhiman2907)

---

*BIG EYE is a learning and development project exploring the integration of AI, computer vision, real-time monitoring, and behavioural analysis into a unified application.*

