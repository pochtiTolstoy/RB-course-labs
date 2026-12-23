from pathlib import Path
import time

import cv2

from detection import YELLOW_MAX, YELLOW_MIN, draw_object, find_object


path = Path(__file__).resolve().parents[1] / "catball.mp4"
video = cv2.VideoCapture(str(path))

try:
    if not video.isOpened():
        raise SystemExit("Cannot open catball.mp4.")

    fps = video.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30

    while True:
        start = time.monotonic()
        success, frame = video.read()
        if not success:
            break

        mask, contour = find_object(frame, YELLOW_MIN, YELLOW_MAX)
        draw_object(frame, contour, "Ball")
        cv2.imshow("Ball detection", frame)

        elapsed = time.monotonic() - start
        delay = int((1 / fps - elapsed) * 1000)
        if delay < 1:
            delay = 1
        if cv2.waitKey(delay) == 27:
            break
finally:
    video.release()
    cv2.destroyAllWindows()
