"""Manually label ball centers in the original evaluation screenshots.

    python vision/label.py vision/data/raw/manual-label

Click a ball's center, then press c (cue), e (eight), s (solid) or t (stripe).
Labels are saved in original-image pixels to vision/data/labels.json after each image.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


CATEGORIES = {"c": "cue", "e": "eight", "s": "solid", "t": "stripe"}
EVAL_IDS = [2711, 2713, 2716, 2728, 2735, 2739, 2741, 2744, 2746, 2747]


def label_image(path, progress):
    image = plt.imread(path)
    height, width = image.shape[:2]
    labels, markers = [], []
    pending = None
    saved = False

    fig, ax = plt.subplots(figsize=(7, 10))
    ax.imshow(image)
    ax.set_axis_off()
    # Zoom the display to the table in the portrait screenshots. Coordinates
    # still refer to the original image, not a cropped or resized copy.
    if height > width:
        ax.set_xlim(0.02 * width, 0.84 * width)
        ax.set_ylim(0.79 * height, 0.10 * height)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.87)
    fig.suptitle(f"{progress}  |  {path.name}\nClick a ball center, then press its category key")
    status = ax.set_title("c: cue | e: eight | s: solid | t: stripe\nu: undo | n: save & next | q: quit | f: full image", fontsize=10)
    cursor, = ax.plot([], [], "+", color="cyan", markersize=11, markeredgewidth=2)

    def click(event):
        nonlocal pending
        if event.inaxes == ax and event.button == 1 and event.xdata is not None:
            # Ignore clicks made while the toolbar's pan/zoom mode is active.
            toolbar = getattr(fig.canvas, "toolbar", None)
            if toolbar is not None and toolbar.mode:
                return
            pending = (round(float(event.xdata), 2), round(float(event.ydata), 2))
            cursor.set_data([pending[0]], [pending[1]])
            fig.canvas.draw_idle()

    def key(event):
        nonlocal pending, saved
        if event.key in CATEGORIES and pending is not None:
            x, y = pending
            kind = CATEGORIES[event.key]
            labels.append({"type": kind, "x": x, "y": y})
            dot, = ax.plot(x, y, "+", color="lime", markersize=9, markeredgewidth=2)
            text = ax.text(x + 10, y - 10, f"{len(labels)} {kind}", color="white",
                           fontsize=9, bbox={"facecolor": "black", "alpha": 0.8, "pad": 1})
            markers.append((dot, text))
            pending = None
            cursor.set_data([], [])
        elif event.key == "u":
            if pending is not None:
                pending = None
                cursor.set_data([], [])
            elif labels:
                labels.pop()
                for artist in markers.pop():
                    artist.remove()
        elif event.key == "f":
            ax.set_xlim(-0.5, width - 0.5)
            ax.set_ylim(height - 0.5, -0.5)
        elif event.key == "n":
            if pending is not None or not labels:
                print("Finish the pending label and label all balls before saving.")
                return
            saved = True
            plt.close(fig)
        elif event.key == "q":
            plt.close(fig)
        status.set_text(f"{len(labels)} labeled | c: cue | e: eight | s: solid | t: stripe\nu: undo | n: save & next | q: quit | f: full image")
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", click)
    fig.canvas.mpl_connect("key_press_event", key)
    plt.show()
    return labels if saved else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing the 10 evaluation images")
    parser.add_argument("--output", type=Path, default=Path("vision/data/labels.json"))
    args = parser.parse_args()

    # Remove default Matplotlib shortcuts that conflict with labeling keys.
    keys = set(CATEGORIES) | {"u", "n", "q", "f"}
    for name in plt.rcParams:
        if name.startswith("keymap."):
            plt.rcParams[name] = [k for k in plt.rcParams[name] if k not in keys]

    images = {p.name.upper(): p for p in args.folder.iterdir() if p.is_file()}
    paths = [images.get(f"IMG_{number}.PNG") for number in EVAL_IDS]
    missing = [f"IMG_{n}.PNG" for n, p in zip(EVAL_IDS, paths) if p is None]
    if missing:
        raise SystemExit("Missing screenshots: " + ", ".join(missing))

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(output.read_text()) if output.exists() else {}
    for i, path in enumerate(paths, start=1):
        if path.name in data:
            continue
        labels = label_image(path, f"{i}/{len(paths)}")
        if labels is None:
            print("Stopped. Previously completed images are saved; current image was not saved.")
            break
        data[path.name] = labels
        output.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Saved {path.name}: {len(labels)} balls")
    print(f"Completed {sum(p.name in data for p in paths)}/{len(paths)} images. Labels: {output}")


if __name__ == "__main__":
    main()
