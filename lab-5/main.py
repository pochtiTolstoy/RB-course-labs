import argparse
import csv
import math
from pathlib import Path

import numpy as np

from aruco_tools import find_markers, load_calibration, read_photo


def main():
    parser = argparse.ArgumentParser(description="Compare measured and ArUco distances.")
    parser.add_argument("calibration", type=Path)
    parser.add_argument("measurements", type=Path, help="CSV columns: file,actual_m")
    parser.add_argument("--marker-size-m", type=float, required=True)
    parser.add_argument("--id", type=int, default=0, help="Marker ID")
    parser.add_argument("--output", type=Path, default=Path("aruco-results.csv"))
    args = parser.parse_args()
    matrix, distortion, image_size = load_calibration(args.calibration)

    results = []
    seen = set()
    with args.measurements.open(newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["file", "actual_m"]:
            raise SystemExit("CSV header must be: file,actual_m")
        for row in reader:
            path = (args.measurements.parent / row["file"]).resolve()
            if path in seen:
                raise SystemExit("Duplicate photo: " + str(path))
            seen.add(path)
            actual = float(row["actual_m"])
            if not math.isfinite(actual) or actual <= 0:
                raise SystemExit("Measured distance must be positive: " + str(path))

            image = read_photo(path, image_size)
            markers = find_markers(image, args.marker_size_m, matrix, distortion)
            if args.id not in markers:
                raise SystemExit(f"Marker {args.id} not found in {path.name}.")
            _, translation = markers[args.id]
            estimate = np.linalg.norm(translation)
            error = abs(estimate - actual)
            results.append([row["file"], f"{estimate:.4f}", f"{actual:.4f}", f"{error:.4f}"])
            print(f"{path.name}: ArUco {estimate:.3f} m, measured {actual:.3f} m")

    if len(results) < 5:
        raise SystemExit("Need at least 5 different photos with measurements.")
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "aruco_m", "actual_m", "absolute_error_m"])
        writer.writerows(results)


if __name__ == "__main__":
    main()
