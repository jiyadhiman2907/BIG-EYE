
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

        self.alert_files = {
            "possible_prolonged_eye_closure": "eye_closure.wav",
            "possible_yawn": "possible_yawn.wav",
        }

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

        # Don't restart the same alert unnecessarily.
        if (
            self.current_alert == alert_type
            and self.current_process is not None
            and self.current_process.poll() is None
        ):
            return True

        # A new behaviour takes priority over the current recording.
        self._stop_current_audio()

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

    def _stop_current_audio(self):
        if (
            self.current_process is not None
            and self.current_process.poll() is None
        ):
            self.current_process.terminate()

            try:
                self.current_process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.current_process.kill()
                self.current_process.wait()

        self.current_process = None
        self.current_alert = None

    def update(self):
        # Clear the current alert after its recording finishes.
        if (
            self.current_process is not None
            and self.current_process.poll() is not None
        ):
            self.current_process = None
            self.current_alert = None

    def close(self):
        self._stop_current_audio()
