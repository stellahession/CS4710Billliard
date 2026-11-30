"""Vision: detect(image_path) -> TableState.

    python -m vision.detect <screenshot.png>      # prints the TableState as JSON

Input: portrait Billiard Shot Studio screenshots from an iPhone, with Tournament Blue cloth,
the default 8-ft table, and ball paths hidden. The cue stick may cover part of a ball.

Steps:
  1. crop_table: keep pixels in the felt's HSV range. Rows and columns that are mostly felt
     give the table's box, so balls and the cue stick don't affect it. Trim 3% of the short
     side to remove the cushions, then resize so the short side is 512 px.
  2. find_balls: measure how different each pixel is from the median felt colour and run
     cv2.HoughCircles. A ball's radius is about 13 px at this scale.
  3. classify_ball: by the share of white and dark pixels, a ball is cue (mostly white),
     eight (mostly dark), stripe (some white) or solid.
  4. detect: give ids 0 cue, 1-7 solids, 8 eight, 9-15 stripes. Numbers within a group follow
     scan order, not the printed number. Rotate the portrait image onto the horizontal model
     table and convert to metres, keeping every ball inside the cushions.

All thresholds were tuned on the 25 development screenshots in vision/data/raw/. The 10
evaluation screenshots in vision/data/raw/manual-label/ are checked by vision/evaluate.py.
"""
import sys

import cv2
import numpy as np

from core.state import Ball, TableState, TABLE_W, TABLE_H, BALL_R


def crop_table(image):
    """Find the Tournament Blue felt and crop to the playing surface."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (95, 60, 150), (110, 115, 240)) > 0
    # Felt rows/columns are the ones that are mostly felt. Counting pixels this way
    # ignores balls, the cue stick, and small blue UI elements.
    cols, rows = mask.sum(axis=0), mask.sum(axis=1)
    xs = np.flatnonzero(cols > 0.5 * cols.max())
    ys = np.flatnonzero(rows > 0.5 * rows.max())
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("Could not find the blue pool table.")
    x, y = xs[0], ys[0]
    w, h = xs[-1] + 1 - x, ys[-1] + 1 - y
    if not 1.7 < max(w, h) / min(w, h) < 2.3 or min(w, h) < 100:
        raise ValueError("Could not identify the playing surface.")

    # The felt mask includes the tops of the cushions. Remove their width
    # (about 3% of the short side) so the crop edges are the cushion noses.
    inset = round(min(w, h) * 0.030)
    crop = image[y + inset:y + h - inset, x + inset:x + w - inset]
    scale = 512 / min(crop.shape[:2])
    return cv2.resize(crop, None, fx=scale, fy=scale)


def find_balls(table):
    """Find circles using contrast against the felt color."""
    felt = np.median(table.reshape(-1, 3), axis=0)
    contrast = np.max(np.abs(table.astype(float) - felt), axis=2).astype(np.uint8)
    contrast = cv2.GaussianBlur(contrast, (3, 3), 0)
    # The short side is 512 px for a 44 in wide table, so a 2.25 in ball has a radius of about 13 px.
    circles = cv2.HoughCircles(
        contrast, cv2.HOUGH_GRADIENT, dp=1, minDist=22,
        param1=70, param2=15, minRadius=10, maxRadius=16,
    )
    return [] if circles is None else circles[0]


def classify_ball(hsv, x, y, radius):
    """Classify a ball by the proportions of white and dark pixels."""
    yy, xx = np.ogrid[:hsv.shape[0], :hsv.shape[1]]
    pixels = hsv[(xx - x) ** 2 + (yy - y) ** 2 < (0.85 * radius) ** 2]
    saturation = pixels[:, 1]
    value = pixels[:, 2]
    white = np.mean((saturation < 45) & (value > 185))
    dark = np.mean(value < 65)
    if white > 0.65:
        return "cue"
    if dark > 0.65:
        return "eight"
    if white > 0.15:
        return "stripe"
    return "solid"


def detect(image_path: str) -> TableState:
    """Convert a screenshot into the shared table state in meters."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    table = crop_table(image)
    height, width = table.shape[:2]
    hsv = cv2.cvtColor(table, cv2.COLOR_BGR2HSV)
    circles = find_balls(table)
    ids = {"cue": iter([0]), "eight": iter([8]),
           "solid": iter(range(1, 8)), "stripe": iter(range(9, 16))}
    # If the cue or eight id is already taken, keep the ball as its closest
    # group instead of dropping it, so it still counts as an obstacle.
    fallback = {"cue": "stripe", "eight": "solid"}
    balls = []
    for x, y, radius in sorted(circles, key=lambda c: (c[1], c[0])):
        kind = classify_ball(hsv, x, y, radius)
        ball_id = next(ids[kind], None)
        if ball_id is None and kind in fallback:
            ball_id = next(ids[fallback[kind]], None)
        if ball_id is None:
            continue
        # Rotate portrait positions 90 degrees clockwise to the horizontal table model:
        # the top of the image becomes the right end of the table (x = TABLE_W).
        if height > width:
            table_x = (1 - y / height) * TABLE_W
            table_y = (1 - x / width) * TABLE_H
        else:
            table_x = x / width * TABLE_W
            table_y = (1 - y / height) * TABLE_H
        # Keep every ball fully inside the cushions.
        table_x = np.clip(table_x, BALL_R, TABLE_W - BALL_R)
        table_y = np.clip(table_y, BALL_R, TABLE_H - BALL_R)
        balls.append(Ball(ball_id, float(table_x), float(table_y)))
    return TableState(balls)


if __name__ == "__main__":
    print(detect(sys.argv[1]).to_json())
