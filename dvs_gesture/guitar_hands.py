"""On which side of the strumming hand is the other hand when somebody plays air guitar?

    python guitar_hands.py [--readouts WORK_DIR ...]

Takes the encoded input of all training subjects (cache, no test data). The busiest spot of a
recording is taken as the strumming hand. Spikes at least --distance pixels to the left or to
the right of it count as the other arm: their share of all spikes says how visible it is, and
side = (right - left) / (right + left) where it is. Left and right are those of the image.
The busiest spot could be the wrong hand, so check the pictures.

With --readouts (folders of ensemble.py) it also compares this with the predictions.

Files in --out:
  subjects.png     mean input of every subject's guitar recordings
  recordings.png   every guitar recording; mirrored ones have a red title
  summary.txt      one row per subject, and accuracy by side and by visibility
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter
from tonic.datasets import DVSGesture

from data import CACHE_DIR, DATA_DIR, RESULTS_DIR
from input_stats import CROP_MS, density, load_training

GUITAR = 9
CLEAR = 0.33  # |side| above this counts as one side
GROUPS = ("right", "left", "unclear")


def other_hand(image, distance):
    """(column of the strumming hand, side, share) of one recording."""
    smooth = uniform_filter(image, size=5)
    _, column = np.unravel_index(smooth.argmax(), image.shape)
    columns = image.sum(axis=0)
    left = columns[:max(column - distance + 1, 0)].sum()
    right = columns[column + distance:].sum()
    return column, (right - left) / max(right + left, 1), (right + left) / max(columns.sum(), 1)


def group_of(side):
    return "unclear" if abs(side) < CLEAR else "right" if side > 0 else "left"


def sheet(path, title, images, titles, colours, columns):
    rows = -(-len(images) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, text, colour in zip(axes.flat, images, titles, colours):
        # the square root brings out the faint arm
        ax.imshow(np.sqrt(image), cmap="magma", vmin=0)
        ax.set_title(text, fontsize=11, color=colour)
    fig.suptitle(title, fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--readouts", type=Path, nargs="+", default=[])
    parser.add_argument("--distance", type=int, default=7)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "guitar_hands")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tables, labels, users, order = load_training(args.data, args.cache)
    guitar = sorted(np.flatnonzero(labels == GUITAR), key=lambda i: (users[i], order[i]))
    users, order = users[guitar], order[guitar]
    images = np.array([density(tables[i], 0, CROP_MS) for i in guitar])
    measured = [other_hand(image, args.distance) for image in images]
    side = np.array([m[1] for m in measured])
    share = np.array([m[2] for m in measured])
    group = np.array([group_of(s) for s in side])

    lines = [f"{len(guitar)} guitar recordings; other arm = spikes at least {args.distance} px left "
             "or right of the busiest spot", "",
             f"{'subject':>7} {'n':>3} {'right':>6} {'left':>5} {'unclear':>8} {'mean side':>10} "
             f"{'visible share':>14}"]
    subjects = np.unique(users)
    for s in subjects:
        mask = users == s
        counts = [(group[mask] == g).sum() for g in GROUPS]
        lines.append(f"{s:7d} {mask.sum():3d} {counts[0]:6d} {counts[1]:5d} {counts[2]:8d} "
                     f"{side[mask].mean():10.2f} {100 * share[mask].mean():13.1f}%")
    lines.append(f"{'all':>7} {len(guitar):3d} " + " ".join(
        f"{(group == g).sum():{w}d}" for g, w in zip(GROUPS, (6, 5, 8))))

    sheet(args.out / "subjects.png", "Air guitar: mean input per subject (square root scale)",
          [images[users == s].mean(axis=0) for s in subjects],
          [f"subject {s}, side {side[users == s].mean():.2f}" for s in subjects],
          ["red" if side[users == s].mean() < -CLEAR else "black" for s in subjects], 6)
    sheet(args.out / "recordings.png", "Air guitar recordings (square root scale)", images,
          [f"s{s}  side {a:.2f}  arm {100 * b:.0f}%" for s, a, b in zip(users, side, share)],
          ["red" if g == "left" else "grey" if g == "unclear" else "black" for g in group], 10)

    if args.readouts:
        from margins import load_readouts
        names = DVSGesture.classes
        parts = [load_readouts(d.resolve()) for d in args.readouts]
        data = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
        row_of = {index: row for row, index in enumerate(order)}
        picked = [(i, row_of[data["index"][i]]) for i in np.flatnonzero(data["y"] == GUITAR)]
        if any(users[row] != data["subject"][i] for i, row in picked):
            raise SystemExit("The readouts come from another copy of the dataset")
        row = np.array([r for _, r in picked])
        predicted = data["p"][[i for i, _ in picked]].argmax(axis=1)
        correct = predicted == GUITAR
        lines += ["", f"Predictions of {len(set(row))} validation recordings "
                      f"({len(row)} with all runs): {100 * correct.mean():.1f}% correct"]
        half = np.median(share[row])
        masks = [(f"other arm {g}", group[row] == g) for g in GROUPS]
        masks += [(f"arm share below {100 * half:.1f}%", share[row] < half),
                  (f"arm share from {100 * half:.1f}%", share[row] >= half)]
        for label, mask in masks:
            accuracy = f"{100 * correct[mask].mean():.1f}%" if mask.any() else "-"
            lines.append(f"  {label:<24} {len(set(row[mask])):3d} recordings  {accuracy:>7} correct")
        lines += ["", "subject   side  arm share  called"]
        for r in sorted(set(row)):
            called = ", ".join(names[c] for c in predicted[row == r])
            lines.append(f"{users[r]:7d} {side[r]:6.2f} {100 * share[r]:9.1f}%  {called}")
    text = "\n".join(lines)
    (args.out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"Figures in {args.out}")


if __name__ == "__main__":
    main()
