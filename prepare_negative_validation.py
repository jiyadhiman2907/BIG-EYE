from pathlib import Path
import shutil

root = Path("datasets/cellphone_clean")

train_images = root / "train/images"
train_labels = root / "train/labels"
valid_images = root / "valid/images"
valid_labels = root / "valid/labels"

negative_images = sorted(train_images.glob("icub_*.jpg"))

if len(negative_images) < 25:
    raise ValueError(
        f"Expected at least 25 negative images, found {len(negative_images)}"
    )

selected_images = negative_images[:25]

for image in selected_images:
    label = train_labels / f"{image.stem}.txt"

    if not label.exists() or label.read_text().strip():
        raise ValueError(f"Missing or non-empty negative label: {label}")

for image in selected_images:
    label = train_labels / f"{image.stem}.txt"

    shutil.move(str(image), str(valid_images / image.name))
    shutil.move(str(label), str(valid_labels / label.name))

print("Negative validation images added:", len(selected_images))
print("Remaining negative training images:", len(list(train_images.glob("icub_*.jpg"))))
print("Validation negative images:", len(list(valid_images.glob("icub_*.jpg"))))