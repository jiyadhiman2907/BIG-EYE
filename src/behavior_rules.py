import time


class BehaviorRules:
    def __init__(
        self,
        eye_closed_threshold=0.18,
        eye_closed_duration=2.0,
        mouth_open_threshold=0.35,
        mouth_open_duration=1.5,
        alert_cooldown=5.0,
    ):
        self.eye_closed_threshold = eye_closed_threshold
        self.eye_closed_duration = eye_closed_duration
        self.mouth_open_threshold = mouth_open_threshold
        self.mouth_open_duration = mouth_open_duration
        self.alert_cooldown = alert_cooldown

        self.eye_closed_since = None
        self.mouth_open_since = None

        self.last_eye_alert = None
        self.last_mouth_alert = None

    def update(self, face_data, current_time=None):
        if current_time is None:
            current_time = time.monotonic()

        alerts = []

        # Reset behaviour timers if the face is not detected.
        if (
            not face_data
            or not face_data.get("face_detected", False)
        ):
            self.eye_closed_since = None
            self.mouth_open_since = None
            return alerts

        eye_ratio = face_data.get("eye_closure")
        mouth_ratio = face_data.get("mouth_opening")

        # Rule 1: Prolonged eye closure.
        if eye_ratio is not None:
            if eye_ratio < self.eye_closed_threshold:
                if self.eye_closed_since is None:
                    self.eye_closed_since = current_time

                duration = current_time - self.eye_closed_since

                cooldown_finished = (
                    self.last_eye_alert is None
                    or current_time - self.last_eye_alert
                    >= self.alert_cooldown
                )

                if (
                    duration >= self.eye_closed_duration
                    and cooldown_finished
                ):
                    alerts.append(
                        "possible_prolonged_eye_closure"
                    )
                    self.last_eye_alert = current_time
            else:
                self.eye_closed_since = None
        else:
            self.eye_closed_since = None

        # Rule 2: Sustained mouth opening.
        if mouth_ratio is not None:
            if mouth_ratio > self.mouth_open_threshold:
                if self.mouth_open_since is None:
                    self.mouth_open_since = current_time

                duration = current_time - self.mouth_open_since

                cooldown_finished = (
                    self.last_mouth_alert is None
                    or current_time - self.last_mouth_alert
                    >= self.alert_cooldown
                )

                if (
                    duration >= self.mouth_open_duration
                    and cooldown_finished
                ):
                    alerts.append("possible_yawn")
                    self.last_mouth_alert = current_time
            else:
                self.mouth_open_since = None
        else:
            self.mouth_open_since = None

        return alerts