from pathlib import Path

for split in ["valid", "test"]:
    source_dir = Path(f"datasets/cellphone/{split}/labels")
    output_dir = Path(f"datasets/cellphone/{split}/labels_clean")

    output_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    preserved = 0
    empty = 0
    errors = []

    for label_file in source_dir.glob("*.txt"):
        output_lines = []

        for line_number, line in enumerate(
            label_file.read_text().splitlines(), 1
        ):
            values = line.split()

            if not values:
                continue

            try:
                class_id = int(values[0])
                numbers = [float(value) for value in values[1:]]

                if len(values) == 5:
                    output_lines.append(line)
                    preserved += 1

                elif len(numbers) >= 6 and len(numbers) % 2 == 0:
                    x_coords = numbers[0::2]
                    y_coords = numbers[1::2]

                    x_center = (min(x_coords) + max(x_coords)) / 2
                    y_center = (min(y_coords) + max(y_coords)) / 2
                    width = max(x_coords) - min(x_coords)
                    height = max(y_coords) - min(y_coords)

                    output_lines.append(
                        f"{class_id} {x_center:.8f} {y_center:.8f} "
                        f"{width:.8f} {height:.8f}"
                    )
                    converted += 1

                else:
                    raise ValueError("Unsupported annotation format")

            except Exception as error:
                errors.append(
                    f"{label_file.name}, line {line_number}: {error}"
                )

        (output_dir / label_file.name).write_text(
            "\n".join(output_lines) + ("\n" if output_lines else "")
        )

        if not output_lines:
            empty += 1

    print(f"\n{split.upper()} SUMMARY")
    print("Converted polygon rows:", converted)
    print("Preserved bounding-box rows:", preserved)
    print("Empty label files:", empty)
    print("Errors:", len(errors))

    for error in errors[:10]:
        print(error)