from pathlib import Path
import shutil

SOURCE = Path("datasets/cellphone")
DESTINATION = Path("datasets/cellphone_clean")

splits = ["train", "valid", "test"]

if DESTINATION.exists():
    raise FileExistsError(
        f"{DESTINATION} already exists. Nothing was overwritten."
    )

for split in splits:
    source_images = SOURCE / split / "images"
    source_labels = SOURCE / split / "labels_clean"

    destination_images = DESTINATION / split / "images"
    destination_labels = DESTINATION / split / "labels"

    if not source_images.exists():
        raise FileNotFoundError(source_images)

    if not source_labels.exists():
        raise FileNotFoundError(source_labels)

    destination_images.mkdir(parents=True)
    destination_labels.mkdir(parents=True)

    shutil.copytree(
        source_images,
        destination_images,
        dirs_exist_ok=True
    )

    for label_file in source_labels.glob("*.txt"):
        shutil.copy2(label_file, destination_labels / label_file.name)

    print(
        f"{split.upper()}: "
        f"{len(list(destination_images.iterdir()))} images copied, "
        f"{len(list(destination_labels.glob('*.txt')))} labels copied"
    )

yaml_content = """train: train/images
val: valid/images
test: test/images

nc: 1
names: ['phone']
"""

(DESTINATION / "data.yaml").write_text(yaml_content)

print("\nClean dataset created successfully.")
print("Location:", DESTINATION)