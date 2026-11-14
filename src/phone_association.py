
class PhoneAssociation:
    def __init__(self, proximity_margin=0.08, overlap_threshold=0.50):
        self.proximity_margin = proximity_margin
        self.overlap_threshold = overlap_threshold

    def is_phone_with_person(self, phone_box, person_box):
        px1, py1, px2, py2 = phone_box
        x1, y1, x2, y2 = person_box

        phone_width = max(0, px2 - px1)
        phone_height = max(0, py2 - py1)
        phone_area = phone_width * phone_height

        if phone_area == 0 or x2 <= x1 or y2 <= y1:
            return False

        # Calculate intersection between the phone and person boxes.
        ix1 = max(px1, x1)
        iy1 = max(py1, y1)
        ix2 = min(px2, x2)
        iy2 = min(py2, y2)

        intersection_width = max(0, ix2 - ix1)
        intersection_height = max(0, iy2 - iy1)
        intersection_area = intersection_width * intersection_height

        overlap_ratio = intersection_area / phone_area

        if overlap_ratio >= self.overlap_threshold:
            return True

        # Check whether the phone centre is near the person's box.
        phone_center_x = (px1 + px2) / 2
        phone_center_y = (py1 + py2) / 2

        margin_x = (x2 - x1) * self.proximity_margin
        margin_y = (y2 - y1) * self.proximity_margin

        expanded_person_box = (
            x1 - margin_x,
            y1 - margin_y,
            x2 + margin_x,
            y2 + margin_y
        )

        ex1, ey1, ex2, ey2 = expanded_person_box

        return (
            ex1 <= phone_center_x <= ex2
            and ey1 <= phone_center_y <= ey2
        )

    def associate(self, phone_detections, selected_person):
        if selected_person is None:
            return [], phone_detections

        person_box = selected_person["box"]

        associated_phones = []
        other_phones = []

        for phone in phone_detections:
            if self.is_phone_with_person(
                phone["box"],
                person_box
            ):
                associated_phones.append(phone)
            else:
                other_phones.append(phone)

        return associated_phones, other_phones
