import argparse
from datetime import datetime
from pathlib import Path

import cv2


parser = argparse.ArgumentParser(description="Capture unmodified photos from a camera.")
parser.add_argument("--camera", type=int, default=0, help="Camera index")
parser.add_argument("--output", type=Path,
                    default=Path(__file__).resolve().parent / "photos")
args = parser.parse_args()
photos = args.output
camera = cv2.VideoCapture(args.camera)

try:
    if not camera.isOpened():
        raise SystemExit("Cannot open the camera.")

    print("Press S to save a photo. Press Esc to exit.")
    while True:
        success, frame = camera.read()
        if not success:
            print("Cannot read a frame from the camera.")
            break

        cv2.imshow("Camera capture", frame)
        key = cv2.waitKey(1)
        if key == 27:
            break
        if key == ord("s") or key == ord("S"):
            photos.mkdir(parents=True, exist_ok=True)
            name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".png"
            path = photos / name
            if cv2.imwrite(str(path), frame):
                print("Saved:", path)
            else:
                print("Cannot save the photo.")
finally:
    camera.release()
    cv2.destroyAllWindows()
