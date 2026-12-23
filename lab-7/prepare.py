import argparse
import csv
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description="Prepare the 50-image YOLO dataset.")
    parser.add_argument("coco128", type=Path, help="Extracted COCO128 directory")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "dataset")
    args = parser.parse_args()
    manifest = Path(__file__).parent / "dataset.csv"
    with manifest.open(newline="") as file:
        rows = list(csv.DictReader(file))

    images = args.coco128 / "images" / "train2017"
    for row in rows:
        path = images / row["file"]
        if not path.is_file():
            raise SystemExit("COCO image not found: " + str(path))

    for row in rows:
        folder = args.output / row["split"] / row["class"]
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(images / row["file"], folder / row["file"])
    print(f"Prepared {len(rows)} images in {args.output}")


if __name__ == "__main__":
    main()
