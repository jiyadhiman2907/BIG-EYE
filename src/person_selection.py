
class PersonSelector:
    def __init__(self):
        self.selected_id = None

    def select_person(self, track_id):
        self.selected_id = int(track_id)
        print(f"BIG EYE is now monitoring Person ID {self.selected_id}")

    def clear_selection(self):
        self.selected_id = None
        print("Person selection cleared.")

    def get_selected_person(self, tracked_objects):
        if self.selected_id is None:
            return None

        for person in tracked_objects:
            if (
                person["label"] == "person"
                and person["id"] == self.selected_id
            ):
                return person

        return None

    def get_available_people(self, tracked_objects):
        people = []

        for item in tracked_objects:
            if item["label"] == "person":
                people.append({
                    "id": item["id"],
                    "box": item["box"],
                    "confidence": item["confidence"]
                })

        return people
