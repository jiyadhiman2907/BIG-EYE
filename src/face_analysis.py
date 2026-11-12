
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path


class FaceAnalyzer:
    def __init__(self):
        model_path = (
            Path(__file__).parent
            / "models"
            / "face_landmarker.task"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Face Landmarker model not found: {model_path}"
            )

        base_options = mp.tasks.BaseOptions(
            model_asset_path=str(model_path)
        )

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        self.landmarker = (
            mp.tasks.vision.FaceLandmarker.create_from_options(
                options
            )
        )

        self.frame_timestamp_ms = 0

        # Approximate 3D facial reference points for head-pose estimation.
        self.face_3d_points = np.array([
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, -330.0, -65.0),     # Chin
            (-225.0, 170.0, -135.0),  # Left eye outer corner
            (225.0, 170.0, -135.0),   # Right eye outer corner
            (-150.0, -150.0, -125.0), # Left mouth corner
            (150.0, -150.0, -125.0),  # Right mouth corner
        ], dtype=np.float64)

        self.pose_landmark_indices = [
            1, 152, 33, 263, 61, 291
        ]

    def analyze(self, frame):
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        self.frame_timestamp_ms += 33

        results = self.landmarker.detect_for_video(
            mp_image,
            self.frame_timestamp_ms,
        )

        if not results.face_landmarks:
            return {
                "face_detected": False,
                "eye_closure": None,
                "mouth_opening": None,
                "eye_box": None,
                "mouth_box": None,
                "head_yaw_degrees": None,
                "head_direction": None,
            }

        landmarks = results.face_landmarks[0]
        height, width = frame.shape[:2]

        def point(index):
            landmark = landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            return (
                max(0, min(width - 1, x)),
                max(0, min(height - 1, y)),
            )

        def distance(a, b):
            return (
                (a[0] - b[0]) ** 2
                + (a[1] - b[1]) ** 2
            ) ** 0.5

        def make_box(indices, padding=12):
            points = [point(index) for index in indices]

            x1 = max(
                0,
                min(p[0] for p in points) - padding,
            )
            y1 = max(
                0,
                min(p[1] for p in points) - padding,
            )
            x2 = min(
                width - 1,
                max(p[0] for p in points) + padding,
            )
            y2 = min(
                height - 1,
                max(p[1] for p in points) + padding,
            )

            return (x1, y1, x2, y2)

        # Eye closure measurement.
        left_eye_vertical = distance(
            point(159),
            point(145),
        )
        left_eye_horizontal = distance(
            point(33),
            point(133),
        )

        right_eye_vertical = distance(
            point(386),
            point(374),
        )
        right_eye_horizontal = distance(
            point(362),
            point(263),
        )

        left_ratio = (
            left_eye_vertical
            / max(left_eye_horizontal, 1)
        )

        right_ratio = (
            right_eye_vertical
            / max(right_eye_horizontal, 1)
        )

        eye_ratio = (left_ratio + right_ratio) / 2

        # Mouth opening measurement.
        mouth_vertical = distance(
            point(13),
            point(14),
        )
        mouth_horizontal = distance(
            point(61),
            point(291),
        )

        mouth_ratio = (
            mouth_vertical
            / max(mouth_horizontal, 1)
        )

        # Eye and mouth bounding boxes.
        eye_box = make_box(
            [33, 133, 159, 145, 362, 263, 386, 374],
            padding=12,
        )

        mouth_box = make_box(
            [61, 291, 13, 14, 78, 308],
            padding=12,
        )

        # Estimate head rotation using solvePnP.
        image_points = np.array(
            [point(index) for index in self.pose_landmark_indices],
            dtype=np.float64,
        )

        focal_length = float(width)
        center = (
            width / 2,
            height / 2,
        )

        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ], dtype=np.float64)

        distortion_coefficients = np.zeros(
            (4, 1),
            dtype=np.float64,
        )

        success, rotation_vector, translation_vector = (
            cv2.solvePnP(
                self.face_3d_points,
                image_points,
                camera_matrix,
                distortion_coefficients,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        )

        head_yaw = None
        head_direction = None

        if success:
            rotation_matrix, _ = cv2.Rodrigues(
                rotation_vector
            )

            angles, _, _, _, _, _ = cv2.RQDecomp3x3(
                rotation_matrix
            )

            head_yaw = float(angles[1])

            # A 20-degree starting threshold.
            if head_yaw > 20:
                head_direction = "right"
            elif head_yaw < -20:
                head_direction = "left"
            else:
                head_direction = "center"

        return {
            "face_detected": True,
            "eye_closure": round(eye_ratio, 4),
            "mouth_opening": round(mouth_ratio, 4),
            "eye_box": eye_box,
            "mouth_box": mouth_box,
            "head_yaw_degrees": (
                round(head_yaw, 2)
                if head_yaw is not None
                else None
            ),
            "head_direction": head_direction,
        }

    def close(self):
        self.landmarker.close()
