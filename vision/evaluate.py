"""Evaluate the detector against manually labeled portrait screenshots.

    python -m vision.evaluate vision/data/raw/manual-label

Reports detection rate, precision, classification accuracy, and average and maximum
position error, using the labels in vision/data/labels.json.
"""
import argparse
import json
import math
from pathlib import Path

from core.state import TABLE_W, TABLE_H, BALL_R
from vision.detect import detect

# Reference cushion boundaries in original-image pixels (1206 x 2622 portrait
# screenshots). They were measured by hand from pixel brightness profiles across
# each rail of a development screenshot (IMG_2708): each value is where the dark
# cushion line meets the playing surface. Because they don't come from
# detect.py's crop, any crop error shows up in the position error.
LEFT, RIGHT = 148, 888
TOP, BOTTOM = 432, 1913
MATCH_DISTANCE = BALL_R


def ground_truth_position(label):
    """Convert original portrait pixel coordinates to table metres."""
    x = (BOTTOM - label['y']) / (BOTTOM - TOP) * TABLE_W
    y = (RIGHT - label['x']) / (RIGHT - LEFT) * TABLE_H
    return x, y


def ball_type(ball_id):
    if ball_id == 0:
        return 'cue'
    if ball_id == 8:
        return 'eight'
    return 'solid' if ball_id < 8 else 'stripe'


def match_balls(labels, predictions):
    """Match nearby centers one-to-one, without considering ball type."""
    candidates = []
    for i, label in enumerate(labels):
        x, y = ground_truth_position(label)
        for j, ball in enumerate(predictions):
            distance = math.hypot(x - ball.x, y - ball.y)
            if distance <= MATCH_DISTANCE:
                candidates.append((distance, i, j))

    used_labels, used_predictions = set(), set()
    matches = []
    for distance, i, j in sorted(candidates):
        if i not in used_labels and j not in used_predictions:
            used_labels.add(i)
            used_predictions.add(j)
            correct = labels[i]['type'] == ball_type(predictions[j].id)
            matches.append((distance, correct))
    return matches


def evaluate(image_dir, labels_path):
    labels_by_image = json.loads(labels_path.read_text())
    total_labels = total_predictions = total_matches = total_correct = 0
    total_error = max_error = 0.0
    print('Image             Labels  Predicted  Matched  Correct  Mean error (mm)')
    for name, labels in sorted(labels_by_image.items()):
        predictions = detect(str(image_dir / name)).balls
        matches = match_balls(labels, predictions)
        correct = sum(ok for _, ok in matches)
        error = sum(distance for distance, _ in matches)
        mean_mm = f'{1000 * error / len(matches):.2f}' if matches else 'N/A'
        print(f'{name:17} {len(labels):6} {len(predictions):10} '
              f'{len(matches):8} {correct:8} {mean_mm:>16}')
        total_labels += len(labels)
        total_predictions += len(predictions)
        total_matches += len(matches)
        total_correct += correct
        total_error += error
        max_error = max([max_error] + [distance for distance, _ in matches])

    print(f'\nImages: {len(labels_by_image)}')
    print(f'Ground truth balls: {total_labels}')
    print(f'Predicted balls: {total_predictions}')
    print(f'Matched balls: {total_matches}')
    print(f'Missed balls: {total_labels - total_matches}')
    print(f'False positives: {total_predictions - total_matches}')
    print(f'Correct classifications: {total_correct}')
    if total_labels:
        print(f'Detection rate: {total_matches / total_labels:.2%}')
    if total_predictions:
        print(f'Detection precision: {total_matches / total_predictions:.2%}')
    if total_matches:
        print(f'Classification accuracy: {total_correct / total_matches:.2%}')
        print(f'Average position error: {1000 * total_error / total_matches:.2f} mm')
        print(f'Maximum position error: {1000 * max_error:.2f} mm')
    print(f'Matching tolerance: {1000 * MATCH_DISTANCE:.2f} mm')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image_dir', type=Path)
    parser.add_argument('--labels', type=Path, default=Path('vision/data/labels.json'))
    args = parser.parse_args()
    evaluate(args.image_dir, args.labels)
