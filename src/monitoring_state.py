
import threading
from datetime import datetime


class MonitoringState:
    def __init__(self):
        self.lock = threading.Lock()

        self.data = {
            "selected_person_id": None,
            "total_phones": 0,
            "associated_phones": 0,
            "other_phones": 0,
            "face_detected": False,
            "eye_status": "Unknown",
            "mouth_status": "Unknown",
            "head_direction": "Unknown",
            "head_yaw_degrees": None,
            "recent_alerts": [],
        }

    def update(self, **values):
        with self.lock:
            self.data.update(values)

    def add_alert(self, alert):
        alert_entry = {
            "type": alert,
            "time": datetime.now().strftime("%H:%M:%S"),
        }

        with self.lock:
            self.data["recent_alerts"].insert(0, alert_entry)
            self.data["recent_alerts"] = self.data["recent_alerts"][:10]

    def get_data(self):
        with self.lock:
            return {
                **self.data,
                "recent_alerts": [
                    alert.copy()
                    for alert in self.data["recent_alerts"]
                ],
            }


monitoring_state = MonitoringState()
