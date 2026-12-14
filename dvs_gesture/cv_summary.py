"""Cross-validation per fold, class, subject and lighting, from the readouts of ensemble.py.

    python ensemble.py WORK_DIR RUN_DIR --swa-epochs 0    # once per fold, writes readouts.npz
    python cv_summary.py WORK_DIR [WORK_DIR ...]          # one folder per fold

Every training subject is predicted by a network that has not seen them. No test data. These are
single checkpoints (last epoch), so the folds differ a little from the last-20-epoch means in
summary.txt of the runs.

Files in --out:
  confusion.png   what each class is called, all folds together
  subjects.png    accuracy of every subject on every class, worst subjects on top
  summary.txt     the tables
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tonic.datasets import DVSGesture

from data import DATA_DIR, NUM_CLASSES, RESULTS_DIR, load_dataset
from margins import LAST_TRAINING_SUBJECT, load_readouts, most_common


def heatmap(path, values, rows, title, xlabel):
    """Percentages with the number in every cell; NaN cells stay empty."""
    fig, ax = plt.subplots(figsize=(16, 2.5 + 0.62 * len(rows)))
    ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i, j in zip(*np.nonzero(~np.isnan(values))):
        ax.text(j, i, f"{values[i, j]:.0f}", ha="center", va="center", fontsize=13,
                color="white" if values[i, j] > 60 else "black")
    ax.set_xticks(range(NUM_CLASSES), [name.replace(" ", "\n") for name in DVSGesture.classes],
                  fontsize=12)
    ax.set_yticks(range(len(rows)), rows, fontsize=13)
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_title(title, fontsize=18)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work_dirs", type=Path, nargs="+", help="folders with a readouts.npz")
    parser.add_argument("--seed", type=int, default=1,
                        help="use this seed only, also where a folder has more")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "cv_summary")
    args = parser.parse_args()

    folds = []
    for folder in args.work_dirs:
        part = load_readouts(folder.resolve())
        keep = part["run"] == f"seed{args.seed}"
        if not keep.any():
            parser.error(f"{folder} has no seed {args.seed}")
        folds.append({k: v[keep] for k, v in part.items()})
    data = {k: np.concatenate([f[k] for f in folds]) for k in folds[0]}
    y, subject, index = data["y"], data["subject"], data["index"]
    if subject.max() > LAST_TRAINING_SUBJECT:
        parser.error("these are readouts of the test set")
    if len(np.unique(index)) != len(index):
        parser.error("a recording is in more than one fold")
    dataset = load_dataset(args.data.resolve(), train=True)
    if (np.array(dataset.users)[index] != subject).any():
        parser.error("the readouts are of another copy of the dataset")
    lighting = np.array(dataset.lighting)[index]
    args.out.mkdir(parents=True, exist_ok=True)

    names = list(DVSGesture.classes)
    called = data["p"].argmax(axis=1)
    correct = called == y
    subjects = np.unique(subject)

    def percent(mask):
        return 100 * correct[mask].mean() if mask.any() else np.nan

    per_fold = np.array([100 * (f["p"].argmax(axis=1) == f["y"]).mean() for f in folds])
    # one row per fold, one column per class
    fold_class = np.array([[percent(np.isin(subject, f["subject"]) & (y == c))
                            for c in range(NUM_CLASSES)] for f in folds])
    spread = f" (sd {per_fold.std(ddof=1):.1f} between folds)" if len(folds) > 1 else ""
    lines = [f"{len(y)} recordings of {len(subjects)} subjects in {len(folds)} folds, "
             f"seed {args.seed}, last epoch",
             f"Mean of the folds {per_fold.mean():.1f}%{spread}, all recordings together "
             f"{100 * correct.mean():.1f}%", "",
             f"{'fold (subjects)':<18} {'n':>4} {'all':>7} {'clapping':>9} {'drums':>7} "
             f"{'guitar':>7} {'other':>7}"]
    for fold, accuracy, classes in zip(folds, per_fold, fold_class):
        label = ", ".join(str(s) for s in np.unique(fold["subject"]))
        lines.append(f"{label:<18} {len(fold['y']):4d} {accuracy:6.1f}% {classes[0]:8.1f}% "
                     f"{classes[8]:6.1f}% {classes[9]:6.1f}% {classes[10]:6.1f}%")

    errors = max((~correct).sum(), 1)
    lines += ["", f"{'class':<16} {'n':>4} {'accuracy':>9} {'worst fold':>11} {'best fold':>10} "
                  f"{'of all errors':>14}  when wrong, called"]
    for c in range(NUM_CLASSES):
        mask = y == c
        lines.append(f"{names[c]:<16} {mask.sum():4d} {percent(mask):8.1f}% "
                     f"{np.nanmin(fold_class[:, c]):10.1f}% {np.nanmax(fold_class[:, c]):9.1f}% "
                     f"{100 * (~correct[mask]).sum() / errors:13.0f}%  "
                     f"{most_common(called[mask & ~correct], names)}")

    lines += ["", f"{'lighting':<16} {'n':>4} {'accuracy':>9} {'subjects':>9} "
                  f"{'same subjects, other light':>27}"]
    for light in np.unique(lighting):
        mask = lighting == light
        # the same people under the other lights, so that hard subjects do not count as light
        rest = np.isin(subject, subject[mask]) & ~mask
        lines.append(f"{light:<16} {mask.sum():4d} {percent(mask):8.1f}% "
                     f"{len(np.unique(subject[mask])):9d} {percent(rest):26.1f}%")

    accuracy = np.array([percent(subject == s) for s in subjects])
    order = np.argsort(accuracy, kind="stable")
    table = np.array([[percent((subject == s) & (y == c)) for c in range(NUM_CLASSES)]
                      for s in subjects])
    lines += ["", f"{'subject':>7} {'n':>4} {'accuracy':>9} {'of all errors':>14}  "
                  "classes below 50%"]
    for i in order:
        mask = subject == subjects[i]
        weak = [f"{names[c]} ({table[i, c]:.0f}%)" for c in range(NUM_CLASSES)
                if table[i, c] < 50]
        lines.append(f"{subjects[i]:7d} {mask.sum():4d} {accuracy[i]:8.1f}% "
                     f"{100 * (~correct[mask]).sum() / errors:13.0f}%  {', '.join(weak) or '-'}")

    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES))
    np.add.at(confusion, (y, called), 1)
    confusion *= 100 / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    heatmap(args.out / "confusion.png", np.where(confusion > 0, confusion, np.nan), names,
            "Cross-validation: what each class is called (% of its recordings)", "called")
    heatmap(args.out / "subjects.png", table[order],
            [f"subject {subjects[i]} ({accuracy[i]:.0f}%)" for i in order],
            "Cross-validation: accuracy per subject and class (%)", "class")

    text = "\n".join(lines)
    (args.out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"Figures in {args.out}")


if __name__ == "__main__":
    main()
