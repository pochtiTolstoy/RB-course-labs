from pathlib import Path

import cv2
import numpy as np


def load_calibration(path):
    if not Path(path).is_file():
        raise SystemExit("Calibration file not found. Run lab 4 first.")
    with np.load(path) as data:
        return data["matrix"], data["distortion"], tuple(data["image_size"])


def read_photo(path, image_size):
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit("Cannot read photo: " + str(path))
    if (image.shape[1], image.shape[0]) != image_size:
        raise SystemExit("Photo resolution must match lab 4: " + str(path))
    return image


def find_markers(image, marker_size, matrix, distortion):
    if not 0 < marker_size < 10:
        raise SystemExit("Marker size must be a positive length in meters.")
    # Dictionary and pose estimation from CameraCalibration.ipynb, cell 4.
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)

    if hasattr(cv2.aruco, "ArucoDetector"):
        settings = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(dictionary, settings)
        corners, ids, _ = detector.detectMarkers(image)
    else:
        settings = cv2.aruco.DetectorParameters_create()
        corners, ids, _ = cv2.aruco.detectMarkers(image, dictionary, parameters=settings)

    markers = {}
    if ids is None:
        return markers

    half = marker_size / 2
    square = np.array([[-half, half, 0], [half, half, 0],
                       [half, -half, 0], [-half, -half, 0]], dtype=np.float32)
    for index in range(len(ids)):
        marker_id = int(ids[index, 0])
        if marker_id in markers:
            raise SystemExit(f"Marker {marker_id} appears more than once.")
        points = corners[index].reshape(4, 2)
        success, _, translation = cv2.solvePnP(
            square, points, matrix, distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if success and np.isfinite(translation).all() and translation[2, 0] > 0:
            markers[marker_id] = (points, translation.ravel())

    return markers
