import argparse
import csv
from pathlib import Path
import sys

import cv2
import matplotlib
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab-5"))
from aruco_tools import find_markers, load_calibration, read_photo


RELATIVE_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
METRIC_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


def infer_depth(image, model_name, device):
    processor = AutoImageProcessor.from_pretrained(model_name, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(model_name).to(device)
    model.eval()
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model(**inputs)
    result = processor.post_process_depth_estimation(
        output, target_sizes=[(image.height, image.width)]
    )
    return result[0]["predicted_depth"].cpu().numpy()


def marker_depth(depth, corners):
    center = corners.mean(axis=0)
    inside = center + 0.4 * (corners - center)
    mask = np.zeros(depth.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, inside.round().astype(np.int32), 1)
    values = depth[mask != 0]
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise SystemExit("No finite depth values inside a marker.")
    return float(np.median(values))


def distance_ratio(values):
    second_gap = abs(values[1] - values[2])
    if second_gap < 1e-8:
        return "undefined"
    return f"{abs(values[0] - values[1]) / second_gap:.4f}"


def save_map(depth, path, title):
    fig, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    plot = axis.imshow(depth, cmap="viridis")
    axis.set_title(title)
    axis.axis("off")
    fig.colorbar(plot, ax=axis, shrink=0.75)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare two depth maps with ArUco.")
    parser.add_argument("calibration", type=Path)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--marker-size-m", type=float, required=True)
    parser.add_argument("--output", type=Path, default=Path("depth-results"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--relative-model", default=RELATIVE_MODEL)
    parser.add_argument("--metric-model", default=METRIC_MODEL)
    args = parser.parse_args()

    matrix, distortion, image_size = load_calibration(args.calibration)
    frame = read_photo(args.photo, image_size)
    markers = find_markers(frame, args.marker_size_m, matrix, distortion)
    if sorted(markers) != [0, 1, 2]:
        raise SystemExit("The photo must contain markers 0, 1 and 2.")

    # Number markers by their measured Z coordinate, from nearest to farthest.
    ordered_markers = []
    for marker_id in markers:
        _, translation = markers[marker_id]
        ordered_markers.append((translation[2], marker_id))
    ordered_markers.sort()

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    relative = infer_depth(image, args.relative_model, args.device)
    metric = infer_depth(image, args.metric_model, args.device)

    args.output.mkdir(parents=True, exist_ok=True)
    save_map(relative, args.output / "relative.png", "Relative inverse depth")
    save_map(metric, args.output / "metric.png", "Metric depth (m)")
    np.save(args.output / "relative.npy", relative)
    np.save(args.output / "metric.npy", metric)

    relative_values = []
    axial_values = []
    with (args.output / "markers.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["number", "id", "relative_inverse_depth", "metric_m", "aruco_z_m"])
        for number, (axial_value, marker_id) in enumerate(ordered_markers, start=1):
            corners, _ = markers[marker_id]
            relative_value = marker_depth(relative, corners)
            metric_value = marker_depth(metric, corners)
            relative_values.append(relative_value)
            axial_values.append(axial_value)
            writer.writerow([number, marker_id, relative_value, metric_value, axial_value])
            print(f"ID {marker_id}: model {metric_value:.3f} m, ArUco Z {axial_value:.3f} m")

    with (args.output / "ratios.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "gap_12_to_gap_23"])
        writer.writerow(["relative_inverse_depth", distance_ratio(relative_values)])
        writer.writerow(["aruco_z", distance_ratio(axial_values)])
    print("Relative depth ratio:", distance_ratio(relative_values))
    print("ArUco Z ratio:", distance_ratio(axial_values))


if __name__ == "__main__":
    main()
