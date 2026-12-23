import cv2
import numpy as np


YELLOW_MIN = (20, 100, 60)
YELLOW_MAX = (40, 255, 255)
KERNEL = np.ones((5, 5), dtype=np.uint8)


def find_object(frame, lower_color, upper_color):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_color, upper_color)

    # Remove small spots and fill small gaps.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    largest_contour = None
    largest_area = 500
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > largest_area:
            largest_contour = contour
            largest_area = area

    return mask, largest_contour


def draw_object(frame, contour, name):
    text = name + " not found"
    if contour is not None:
        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            x = int(moments["m10"] / moments["m00"])
            y = int(moments["m01"] / moments["m00"])
            cv2.drawContours(frame, [contour], -1, (0, 255, 0), 3)
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
            text = f"{name} center: ({x}, {y})"

    cv2.rectangle(frame, (0, 0), (340, 42), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)
