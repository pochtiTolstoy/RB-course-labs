import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def show_image(position, title, image):
    plt.subplot(3, 2, position)
    plt.title(title)
    if image.ndim == 2:
        plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    else:
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis("off")


parser = argparse.ArgumentParser(description="Compare image filters.")
parser.add_argument("--save", help="Save the result instead of opening a window")
args = parser.parse_args()

source = Path(__file__).resolve().parents[1] / "source.jpg"
image = cv2.imread(str(source))
if image is None:
    raise SystemExit("Cannot open source.jpg.")

blurred = cv2.GaussianBlur(image, (5, 5), 0)

kernel = np.array([[0, -1, 0],
                   [-1, 5, -1],
                   [0, -1, 0]])
sharpened = cv2.filter2D(image, -1, kernel)
unsharp = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gradient_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
gradient_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
edges_x = cv2.convertScaleAbs(gradient_x)
edges_y = cv2.convertScaleAbs(gradient_y)
edges = cv2.addWeighted(edges_x, 0.5, edges_y, 0.5, 0)

edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
combined = cv2.addWeighted(blurred, 0.8, edges_bgr, 0.2, 0)
combined = cv2.addWeighted(combined, 0.5, unsharp, 0.5, 0)

plt.figure(figsize=(10, 9))
show_image(1, "Original", image)
show_image(2, "Gaussian blur", blurred)
show_image(3, "Sharpening kernel", sharpened)
show_image(4, "Unsharp mask", unsharp)
show_image(5, "Sobel edges", edges)
show_image(6, "Combined", combined)
plt.tight_layout()

if args.save:
    plt.savefig(args.save, dpi=160)
else:
    plt.show()
