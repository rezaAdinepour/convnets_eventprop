"""How sure the network is: decision margins from the readouts that ensemble.py saved.

    python ensemble.py WORK_DIR RUN_DIR [RUN_DIR ...] --swa-epochs 0    # writes readouts.npz
    python margins.py WORK_DIR [WORK_DIR ...]

Several WORK_DIRs (validation folds) are pooled. The margin is the softmax probability of
the first choice minus that of the second. The signed margin is the probability of the true
class minus the highest other one, so it is negative for an error.

Files in --out:
  margins.png            margins of correct and of wrong predictions
  margins_per_class.png  signed margin of every recording, per class
  summary.txt            accuracy per margin range, and one row per class
  examples.csv           recordings for the spike rasters: confident and right, confident and
                         wrong, borderline (from the first run of each WORK_DIR)
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tonic.datasets import DVSGesture

from data import NUM_CLASSES, RESULTS_DIR
from ensemble import softmax

LAST_TRAINING_SUBJECT = 23
BORDERLINE = 0.2  # margins below this are borderline
CONFIDENT = 0.5   # and above this confident
EDGES = np.linspace(0.0, 1.0, 6)
FOCUS = (8, 9, 0, 7)  # air drums, air guitar, hand clapping, arm roll


def load_readouts(folder):
    """Arrays with one entry per run and recording."""
    with np.load(folder / "readouts.npz") as f:
        runs = [k for k in f.files if k not in ("y", "subjects", "indices")
                and not k.endswith("_swa")]
        n = len(f["y"])
        return dict(folder=np.repeat(folder.name, n * len(runs)),
                    run=np.repeat(runs, n),
                    first_run=np.repeat([r == runs[0] for r in runs], n),
                    position=np.tile(np.arange(n), len(runs)),
                    index=np.tile(f["indices"], len(runs)),
                    subject=np.tile(f["subjects"], len(runs)),
                    y=np.tile(f["y"], len(runs)),
                    p=np.concatenate([softmax(f[r]) for r in runs]))


def most_common(classes, names):
    if len(classes) == 0:
        return "-"
    counts = np.bincount(classes, minlength=NUM_CLASSES)
    return f"{names[counts.argmax()]} ({100 * counts.max() / len(classes):.0f}%)"


def median(values):
    return f"{np.median(values):.2f}" if len(values) else "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work_dirs", type=Path, nargs="+", help="folders with a readouts.npz")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "margins")
    parser.add_argument("--examples", type=int, default=2,
                        help="per class and kind, in examples.csv")
    parser.add_argument("--test", action="store_true", help="allow readouts of the test set")
    args = parser.parse_args()

    parts = [load_readouts(d.resolve()) for d in args.work_dirs]
    data = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    y, p, subject = data["y"], data["p"], data["subject"]
    if subject.max() > LAST_TRAINING_SUBJECT and not args.test:
        parser.error("these are readouts of the test set; pass --test if that is intended")
    args.out.mkdir(parents=True, exist_ok=True)
    names = DVSGesture.classes

    rows = np.arange(len(y))
    order = np.argsort(p, axis=1)
    predicted, second = order[:, -1], order[:, -2]
    margin = p[rows, predicted] - p[rows, second]
    correct = predicted == y
    others = p.copy()
    others[rows, y] = -1.0
    rival = others.argmax(axis=1)  # strongest wrong class
    signed = p[rows, y] - others[rows, rival]

    # margins of right and wrong predictions
    fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    bins = np.linspace(0.0, 1.0, 21)
    for ax, mask, label, color in ((axes[0], correct, "correct", "tab:blue"),
                                   (axes[1], ~correct, "wrong", "tab:red")):
        ax.hist(margin[mask], bins, color=color)
        ax.set_title(f"{label}: {mask.sum()} predictions, median margin {median(margin[mask])}")
        ax.set_ylabel("predictions")
    axes[1].set_xlabel("margin (first minus second probability)")
    fig.tight_layout()
    fig.savefig(args.out / "margins.png", dpi=150)
    plt.close(fig)

    # every recording, per class
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    jitter = rng.uniform(-0.3, 0.3, len(y))
    for mask, label, color in ((correct, "correct", "tab:blue"), (~correct, "wrong", "tab:red")):
        ax.scatter(signed[mask], y[mask] + jitter[mask], s=12, color=color, alpha=0.5,
                   linewidths=0, label=label)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(range(NUM_CLASSES), names)
    ax.invert_yaxis()
    ax.set_xlim(-1.02, 1.02)
    ax.set_xlabel("signed margin (true class minus best other class)")
    ax.set_title("One dot per recording and run")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(args.out / "margins_per_class.png", dpi=150)
    plt.close(fig)

    runs = sorted(set(zip(data["folder"], data["run"])))
    lines = [f"{len(y)} predictions from {len(runs)} runs: "
             + ", ".join(f"{folder}/{run}" for folder, run in runs),
             f"Accuracy {100 * correct.mean():.1f}%, median margin {median(margin[correct])} when "
             f"correct, {median(margin[~correct])} when wrong", "",
             "margin      share of predictions  accuracy  share of all errors"]
    bin_of = np.minimum(np.digitize(margin, EDGES) - 1, len(EDGES) - 2)
    for b in range(len(EDGES) - 1):
        mask = bin_of == b
        accuracy = f"{100 * correct[mask].mean():.1f}%" if mask.any() else "-"
        errors = 100 * (~correct[mask]).sum() / max((~correct).sum(), 1)
        lines.append(f"{EDGES[b]:.1f}-{EDGES[b + 1]:.1f}     {100 * mask.mean():19.1f}%  "
                     f"{accuracy:>8}  {errors:18.0f}%")
    lines += ["", f"{'class':<16} {'n':>4} {'accuracy':>9} {'margin ok':>10} {'margin wrong':>13} "
              f"{f'below {BORDERLINE}':>10}  {'strongest rival':<24} when wrong, called"]
    for c in range(NUM_CLASSES):
        mask = y == c
        if not mask.any():
            continue
        ok, wrong = mask & correct, mask & ~correct
        lines.append(f"{names[c]:<16} {mask.sum():4d} {100 * correct[mask].mean():8.1f}% "
                     f"{median(margin[ok]):>10} {median(margin[wrong]):>13} "
                     f"{100 * (margin[mask] < BORDERLINE).mean():9.0f}%  "
                     f"{most_common(rival[mask], names):<24} {most_common(predicted[wrong], names)}")
    text = "\n".join(lines)
    (args.out / "summary.txt").write_text(text + "\n")
    print(text)

    # recordings to look at in the rasters; one run per folder, so few networks to load
    picks = []
    for c in FOCUS:
        pool = np.flatnonzero((y == c) & data["first_run"])
        by_margin = pool[np.argsort(margin[pool])]
        right, wrong = by_margin[correct[by_margin]], by_margin[~correct[by_margin]]
        sets = (("confident_right", right[margin[right] >= CONFIDENT][::-1]),
                ("confident_wrong", wrong[margin[wrong] >= CONFIDENT][::-1]),
                ("borderline", by_margin[margin[by_margin] < BORDERLINE]))
        used = set()
        for kind, candidates in sets:
            chosen = [i for i in candidates if i not in used][:args.examples]
            used.update(chosen)
            picks += [(kind, i) for i in chosen]
    with open(args.out / "examples.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kind", "folder", "run", "position", "index", "subject", "true",
                         "predicted", "second", "margin"])
        for kind, i in picks:
            writer.writerow([kind, data["folder"][i], data["run"][i], data["position"][i],
                             data["index"][i], subject[i], names[y[i]], names[predicted[i]],
                             names[second[i]], f"{margin[i]:.3f}"])
    print(f"\n{len(picks)} example recordings in {args.out / 'examples.csv'}")
    print(f"Figures in {args.out}")


if __name__ == "__main__":
    main()
