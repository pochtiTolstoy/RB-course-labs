import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Calibrate a camera from chessboard photos.")
    parser.add_argument("photos", type=Path)
    parser.add_argument("--square-mm", type=float, required=True)
    parser.add_argument("--cols", type=int, default=9, help="Inner corners across")
    parser.add_argument("--rows", type=int, default=6, help="Inner corners down")
    parser.add_argument("--output", type=Path, default=Path("calibration.npz"))
    args = parser.parse_args()
    if not args.photos.is_dir():
        raise SystemExit("Photo directory does not exist.")
    if args.cols < 3 or args.rows < 3 or not 0 < args.square_mm < 1000:
        raise SystemExit("Use at least 3 x 3 inner corners and a valid square size.")

    board_size = (args.cols, args.rows)
    # Calibration procedure from CameraCalibration.ipynb, cell 1.
    board_points = np.zeros((args.cols * args.rows, 3), np.float32)
    board_points[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2)
    board_points *= args.square_mm
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    object_points = []
    image_points = []
    image_size = None

    for path in sorted(args.photos.iterdir()):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        image = cv2.imread(str(path))
        if image is None:
            print("Cannot read:", path.name)
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        if image_size is not None and image_size != size:
            raise SystemExit("All calibration photos must have the same resolution.")

        found, corners = cv2.findChessboardCorners(gray, board_size, None)
        if found:
            refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            image_size = size
            object_points.append(board_points)
            image_points.append(refined)
            print("Board found:", path.name)
        else:
            print("Board not found:", path.name)

    if not image_points:
        raise SystemExit("No chessboard corners found in the photos.")

    rms, matrix, distortion, _, _ = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    if not np.isfinite(matrix).all() or not np.isfinite(distortion).all():
        raise SystemExit("Invalid calibration. Retake photos from varied angles.")

    np.savez(args.output, matrix=matrix, distortion=distortion,
             image_size=image_size, rms=rms)
    print("Camera matrix:")
    print(matrix)
    print(f"fx = {matrix[0, 0]:.2f} px, fy = {matrix[1, 1]:.2f} px")
    print(f"Reprojection RMS = {rms:.3f} px")


if __name__ == "__main__":
    main()
