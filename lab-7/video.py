import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from ultralytics import YOLO


def annotate(image, model, font, device):
    result = model.predict(image, imgsz=128, device=device, verbose=False)[0]
    class_id = result.probs.top1
    confidence = float(result.probs.top1conf)

    # Cyrillic overlay required by the assignment.
    label = "НЕТ"
    if class_id == 1:
        label = "ЕСТЬ"

    panel = Image.new("RGB", (195, 40), "black")
    draw = ImageDraw.Draw(panel)
    draw.text((8, 4), f"{label}  {confidence:.0%}", font=font, fill="white")
    width = min(image.shape[1], 195)
    height = min(image.shape[0], 40)
    image[:height, :width] = np.array(panel)[:height, :width]
    return class_id


def main():
    parser = argparse.ArgumentParser(description="Classify video frames with YOLO26.")
    parser.add_argument("--weights", type=Path,
                        default=Path(__file__).resolve().parent / "best.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", help="Use a video file instead of the camera")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not args.weights.is_file():
        raise SystemExit("Trained weights not found. Run train.py or pass --weights.")

    torch.set_num_threads(4)
    model = YOLO(str(args.weights))
    if model.names != {0: "0_absent", 1: "1_present"}:
        raise SystemExit("Expected class 0_absent and class 1_present.")
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        raise SystemExit("Install the DejaVu Sans font.")

    source = args.camera
    if args.video:
        source = args.video
    stream = cv2.VideoCapture(source)
    try:
        if not stream.isOpened():
            raise SystemExit("Cannot open the camera or video file.")

        while True:
            success, image = stream.read()
            if not success:
                break
            annotate(image, model, font, args.device)
            cv2.imshow("Person in frame", image)
            if cv2.waitKey(1) == 27:
                break
    finally:
        stream.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
