
import sys
import subprocess
from pathlib import Path


class VoiceAlerts:
    def __init__(self, audio_folder=None):
        if audio_folder is None:
            audio_folder = (
                Path(__file__).parent.parent
                / "assets"
                / "voice"
            )

        self.audio_folder = Path(audio_folder)
        self.current_process = None
        self.current_alert = None

        # AI-generated voice alerts
        self.alert_files = {
            "possible_yawn": "sleepy.mp3",
            "possible_prolonged_eye_closure": "wakeup.mp3",
        }

        # Yawning has higher priority.
        self.alert_priority = {
            "possible_yawn": 1,
            "possible_prolonged_eye_closure": 2,
        }

        self.pending_alerts = []

    def play_alert(self, alert_type):
        if alert_type not in self.alert_files:
            print(f"Unknown alert type: {alert_type}")
            return False

        audio_path = self.audio_folder / self.alert_files[alert_type]

        if not audio_path.is_file():
            print(f"Audio file not found: {audio_path}")
            return False

        if sys.platform != "darwin":
            print("Audio playback is currently configured for macOS.")
            return False

        self.update()

        # Do not interrupt an alert that is already playing.
        if (
            self.current_process is not None
            and self.current_process.poll() is None
        ):
            if (
                alert_type != self.current_alert
                and alert_type not in self.pending_alerts
            ):
                self.pending_alerts.append(alert_type)

                self.pending_alerts.sort(
                    key=lambda alert: self.alert_priority[alert]
                )

                print(f"Queued voice alert: {alert_type}")

            return True

        return self._start_audio(alert_type)

    def _start_audio(self, alert_type):
        audio_path = self.audio_folder / self.alert_files[alert_type]

        try:
            self.current_process = subprocess.Popen(
                ["afplay", str(audio_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            self.current_alert = alert_type

            print(f"Playing voice alert: {alert_type}")
            return True

        except OSError as error:
            self.current_process = None
            self.current_alert = None

            print(f"Could not play alert: {error}")
            return False

    def update(self):
        # Check whether the current audio has finished.
        if (
            self.current_process is not None
            and self.current_process.poll() is not None
        ):
            print(f"Finished voice alert: {self.current_alert}")

            self.current_process = None
            self.current_alert = None

        # Start the next queued alert after playback finishes.
        if (
            self.current_process is None
            and self.pending_alerts
        ):
            next_alert = self.pending_alerts.pop(0)
            self._start_audio(next_alert)

    def close(self):
        # Explicit application shutdown cleanup.
        if (
            self.current_process is not None
            and self.current_process.poll() is None
        ):
            self.current_process.terminate()
            self.current_process.wait()

        self.current_process = None
        self.current_alert = None
        self.pending_alerts.clear()
