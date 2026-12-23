import argparse
from datetime import datetime
from pathlib import Path

import cv2

from detection import YELLOW_MAX, YELLOW_MIN, draw_object, find_object


SETTINGS = "HSV settings"
SCREENSHOTS = Path(__file__).resolve().parent / "screenshots"


def on_change(value):
    pass


def create_sliders():
    cv2.namedWindow(SETTINGS)
    cv2.createTrackbar("H min", SETTINGS, YELLOW_MIN[0], 179, on_change)
    cv2.createTrackbar("H max", SETTINGS, YELLOW_MAX[0], 179, on_change)
    cv2.createTrackbar("S min", SETTINGS, YELLOW_MIN[1], 255, on_change)
    cv2.createTrackbar("S max", SETTINGS, YELLOW_MAX[1], 255, on_change)
    cv2.createTrackbar("V min", SETTINGS, YELLOW_MIN[2], 255, on_change)
    cv2.createTrackbar("V max", SETTINGS, YELLOW_MAX[2], 255, on_change)


def save_frame(frame, mask, lower, upper):
    SCREENSHOTS.mkdir(exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    frame_saved = cv2.imwrite(str(SCREENSHOTS / (name + "_frame.jpg")), frame)
    mask_saved = cv2.imwrite(str(SCREENSHOTS / (name + "_mask.png")), mask)
    if frame_saved and mask_saved:
        print("Saved", name, "HSV:", lower, upper)
    else:
        print("Cannot save the frame or mask.")


parser = argparse.ArgumentParser(description="Find a colored object on camera.")
parser.add_argument("--camera", type=int, default=0, help="Camera index")
args = parser.parse_args()
camera = cv2.VideoCapture(args.camera)

try:
    if not camera.isOpened():
        raise SystemExit("Cannot open the camera.")

    create_sliders()
    print("Press S to save a frame and mask. Press Esc to exit.")

    while True:
        success, frame = camera.read()
        if not success:
            print("Cannot read a frame from the camera.")
            break

        h_min = cv2.getTrackbarPos("H min", SETTINGS)
        h_max = cv2.getTrackbarPos("H max", SETTINGS)
        s_min = cv2.getTrackbarPos("S min", SETTINGS)
        s_max = cv2.getTrackbarPos("S max", SETTINGS)
        v_min = cv2.getTrackbarPos("V min", SETTINGS)
        v_max = cv2.getTrackbarPos("V max", SETTINGS)

        lower = (h_min, s_min, v_min)
        upper = (h_max, s_max, v_max)
        mask, contour = find_object(frame, lower, upper)
        draw_object(frame, contour, "Object")
        cv2.imshow("Color object detection", frame)
        cv2.imshow("Color mask", mask)

        key = cv2.waitKey(1)
        if key == 27:
            break
        if key == ord("s") or key == ord("S"):
            save_frame(frame, mask, lower, upper)
finally:
    camera.release()
    cv2.destroyAllWindows()
