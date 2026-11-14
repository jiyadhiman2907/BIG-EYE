
class PersonSelector:
    def __init__(self):
        self.selected_id = None

    def select_person(self, track_id):
        self.selected_id = int(track_id)
        print(
            f"BIG EYE is now monitoring Person ID "
            f"{self.selected_id}"
        )

    def clear_selection(self):
        self.selected_id = None
        print("Person selection cleared.")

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

    def get_selected_person(self, tracked_objects):
        people = self.get_available_people(tracked_objects)

        if not people:
            self.selected_id = None
            return None

        # Keep monitoring the currently selected person.
        for person in people:
            if person["id"] == self.selected_id:
                return person

        # Select the first available person if the
        # previous person is no longer visible.
        self.select_person(people[0]["id"])

        return people[0]
