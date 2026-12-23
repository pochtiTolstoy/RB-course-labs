import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_cascade(name):
    if not hasattr(cv2, "CascadeClassifier"):
        raise SystemExit("Install OpenCV 4.x from requirements.txt for Haar cascades.")

    path = Path("/usr/share/opencv4/haarcascades") / name
    if hasattr(cv2, "data"):
        packaged_path = Path(cv2.data.haarcascades) / name
        if packaged_path.is_file():
            path = packaged_path
    if not path.is_file():
        raise SystemExit("Cannot find Haar cascade: " + name)

    cascade = cv2.CascadeClassifier(str(path))
    if cascade.empty():
        raise SystemExit("Cannot load Haar cascade: " + name)
    return cascade


def largest_rectangle(rectangles):
    largest = None
    largest_area = 0
    for x, y, width, height in rectangles:
        area = width * height
        if area > largest_area:
            largest = (x, y, width, height)
            largest_area = area
    return largest


def draw_eye(frame, gray, eye_cascade, x, y, width, height):
    eye_region = gray[y:y + height, x:x + width]
    eyes = eye_cascade.detectMultiScale(eye_region, 1.1, 5, minSize=(12, 12))
    eye = largest_rectangle(eyes)
    if eye is None:
        return False

    dx, dy, w, h = eye
    cv2.rectangle(frame, (x + dx, y + dy), (x + dx + w, y + dy + h),
                  (0, 255, 0), 2)
    return True


def draw_face(frame, face_cascade, eye_cascade, smile_cascade):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    face = largest_rectangle(faces)
    if face is None:
        return []

    x, y, width, height = face
    cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 180, 0), 2)

    # Search for one eye in each half of the upper part of the face.
    eye_y = y + height // 8
    eye_height = height // 2
    half_width = width // 2
    left_eye = draw_eye(frame, gray, eye_cascade, x, eye_y, half_width, eye_height)
    right_eye = draw_eye(frame, gray, eye_cascade, x + half_width, eye_y,
                         width - half_width, eye_height)

    mouth_y = y + height // 2
    mouth = gray[mouth_y:y + height, x:x + width]
    smiles = smile_cascade.detectMultiScale(
        mouth, 1.15, 20, minSize=(width // 2, height // 8)
    )
    smile = largest_rectangle(smiles)

    messages = []
    if smile is None:
        messages.append("Улыбнись")
    else:
        dx, dy, w, h = smile
        cv2.rectangle(frame, (x + dx, mouth_y + dy),
                      (x + dx + w, mouth_y + dy + h), (0, 200, 255), 2)

    if not left_eye or not right_eye:
        messages.append("Открой глаза")
    return messages


def add_status(frame, fps, messages, font):
    fps_text = "FPS: --"
    if fps > 0:
        fps_text = f"FPS: {fps:.1f}"
    cv2.rectangle(frame, (0, 0), (170, 35), (0, 0, 0), -1)
    cv2.putText(frame, fps_text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)

    # Pillow can draw the Cyrillic prompts required by the assignment.
    panel = Image.new("RGB", (frame.shape[1], 65), "black")
    draw = ImageDraw.Draw(panel)
    line_y = 5
    for message in messages:
        draw.text((8, line_y), message, fill="white", font=font)
        line_y += 27
    return cv2.vconcat([frame, np.array(panel)])


def run():
    parser = argparse.ArgumentParser(description="Detect a face, eyes and a smile.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--video", help="Use a video file as input")
    args = parser.parse_args()

    face_cascade = load_cascade("haarcascade_frontalface_default.xml")
    eye_cascade = load_cascade("haarcascade_eye.xml")
    smile_cascade = load_cascade("haarcascade_smile.xml")
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        raise SystemExit("Cannot load DejaVu Sans. Install the DejaVu fonts.")

    source = args.camera
    if args.video:
        source = args.video
    stream = cv2.VideoCapture(source)

    frames = 0
    previous_start = 0
    first_start = 0
    end = 0

    try:
        if not stream.isOpened():
            raise SystemExit("Cannot open the camera or video.")

        print("Press S to save a frame. Press Esc to exit.")
        while True:
            start = time.time()
            success, frame = stream.read()
            if not success:
                if frames == 0:
                    print("Cannot read the first frame.")
                break

            fps = 0
            if previous_start > 0 and start > previous_start:
                fps = 1 / (start - previous_start)
            if frames == 0:
                first_start = start
            previous_start = start

            messages = draw_face(frame, face_cascade, eye_cascade, smile_cascade)
            preview = add_status(frame, fps, messages, font)
            cv2.imshow("Robot camera", preview)
            key = cv2.waitKey(1)
            end = time.time()
            frames += 1

            if key == 27:
                break
            if key == ord("s") or key == ord("S"):
                folder = Path(__file__).resolve().parent / "screenshots"
                folder.mkdir(exist_ok=True)
                name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
                if cv2.imwrite(str(folder / name), preview):
                    print("Saved", name)
                else:
                    print("Cannot save the frame.")
    finally:
        stream.release()
        cv2.destroyAllWindows()
        if frames > 0 and end > first_start:
            elapsed = end - first_start
            print(f"Average FPS: {frames / elapsed:.2f} ({frames} frames in {elapsed:.2f} s)")


if __name__ == "__main__":
    run()
