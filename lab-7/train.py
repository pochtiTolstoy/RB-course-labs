import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train a binary YOLO26 classifier.")
    parser.add_argument("--data", type=Path, default=folder / "dataset")
    parser.add_argument("--initial-weights", default="yolo26n-cls.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--runs", type=Path, default=folder / "runs")
    args = parser.parse_args()
    if not (args.data / "train").is_dir() or not (args.data / "val").is_dir():
        raise SystemExit("Prepare the dataset first.")

    torch.set_num_threads(4)
    model = YOLO(args.initial_weights)
    model.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=128,
                batch=8, workers=0, device=args.device, seed=42,
                project=str(args.runs.resolve()), name="train")
    print("Best weights:", model.trainer.best)


if __name__ == "__main__":
    main()
