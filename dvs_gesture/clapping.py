"""Why does the network miss hand clapping? Training recordings included, no test data.

    python ensemble.py TRAIN_DIR RUN_DIR [...] --swa-epochs 0 --train    # training recordings
    python ensemble.py VAL_DIR RUN_DIR [...] --swa-epochs 0              # validation recordings
    python clapping.py --train TRAIN_DIR [...] --val VAL_DIR [...]

Three questions:
1. Are the same recordings (or subjects) missed by every network, or does it change per seed?
2. What is different about the missed recordings, and do they look like the class they are
   called? (amount, place, size, rhythm, and whether the left and right half move together)
3. Is clapping separable from the other classes with simple features of the same input?
   Logistic regression on a coarse spike map, on the rhythm, and on both, always tested on a
   subject it has not seen. If it finds the claps the network misses, the input is not to blame.

Files in --out:
  subjects.png      mean input of each subject's claps, with the share the networks get right
  missed.png        claps that most networks miss although they trained on them
  recognised.png    claps that most networks get right
  features.png      the features of recognised and missed claps next to the classes they go to
  summary.txt       the tables
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tonic.datasets import DVSGesture

from data import BORDER, CACHE_DIR, DATA_DIR, NUM_CLASSES, RESULTS_DIR
from guitar_hands import sheet
from input_stats import CROP_MS, RHYTHM_BIN_MS, density, load_training, spectrum
from margins import load_readouts, most_common

CLAPPING = 0
RIVALS = (8, 9, 7, 10)  # air drums, air guitar, arm roll, other gestures
SYNC_BIN_MS = 20
MAP_BLOCK = 4           # pixels per side of one cell of the coarse map (32 -> 8)
FREQS = np.fft.rfftfreq(CROP_MS // RHYTHM_BIN_MS, RHYTHM_BIN_MS / 1000.0)
FEATURES = ("spikes (k)", "centre x", "centre y", "spread x", "spread y", "peak Hz",
            "regularity", "modulation", "left-right sync")


def describe(table):
    """The values of FEATURES for one recording."""
    t, x, y, _ = table
    power = spectrum(table)
    band = (FREQS >= 0.5) & (FREQS <= 10.0)
    peak = FREQS[band][power[band].argmax()]
    near = band & (np.abs(FREQS - peak) <= 0.5)
    edges = np.arange(0, CROP_MS + SYNC_BIN_MS, SYNC_BIN_MS)
    middle = np.median(x)
    left, right = (np.histogram(t[mask], edges)[0].astype(float)
                   for mask in (x < middle, x >= middle))
    rate = left + right
    # 1: both halves busy at the same time, -1: in turns
    sync = np.corrcoef(left, right)[0, 1] if left.std() > 0 and right.std() > 0 else 0.0
    return (len(t) / 1000.0, x.mean(), y.mean(), x.std(), y.std(), peak,
            power[near].sum() / max(power[band].sum(), 1e-12),
            rate.std() / rate.mean(), sync)


def coarse_map(image):
    inner = image[BORDER:-BORDER, BORDER:-BORDER]
    cells = inner.shape[0] // MAP_BLOCK
    blocks = inner.reshape(cells, MAP_BLOCK, cells, MAP_BLOCK).sum(axis=(1, 3))
    return np.sqrt(blocks).ravel()


def band_power(table):
    """Share of rate power in 1 Hz bands from 0.5 to 10.5 Hz."""
    power = spectrum(table)
    return [power[(FREQS >= low) & (FREQS < low + 1)].sum() for low in np.arange(0.5, 10.5)]


def pooled(folders):
    parts = [load_readouts(d.resolve()) for d in folders]
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def percent(values):
    return f"{100 * np.mean(values):.1f}%" if len(values) else "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--val", type=Path, nargs="+", required=True)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "clapping")
    args = parser.parse_args()
    train, val = pooled(args.train), pooled(args.val)
    names = list(DVSGesture.classes)

    tables, labels, users, order = load_training(args.data, args.cache)
    row_of = {index: row for row, index in enumerate(order)}
    for part in (train, val):
        part["row"] = np.array([row_of.get(i, -1) for i in part["index"]])
        if ((part["row"] < 0).any() or (users[part["row"]] != part["subject"]).any()
                or (labels[part["row"]] != part["y"]).any()):
            raise SystemExit("The readouts are not of the training set, or of another copy of it")
        part["called"] = part["p"].argmax(axis=1)
        part["correct"] = part["called"] == part["y"]
    args.out.mkdir(parents=True, exist_ok=True)

    claps = np.array(sorted(np.flatnonzero(labels == CLAPPING), key=lambda i: (users[i], order[i])))
    if not set(claps) <= set(train["row"]):
        raise SystemExit("Some claps are in no --train folder; give the folders of both folds")
    trained = np.array([train["correct"][train["row"] == i].mean() for i in claps])
    called = [train["called"][train["row"] == i] for i in claps]
    missed = trained < 0.5
    in_val = val["y"] == CLAPPING
    in_train = train["y"] == CLAPPING

    lines = ["1. WHICH CLAPS ARE MISSED",
             f"training recordings   {percent(train['correct'][in_train])} of clapping right, all classes "
             f"{percent(train['correct'])} ({len(set(zip(train['folder'], train['run'])))} networks)",
             f"validation recordings {percent(val['correct'][in_val])} of clapping right, all classes "
             f"{percent(val['correct'])}",
             f"{len(claps)} recordings, on the networks that trained on them: "
             f"{(trained == 1).sum()} always right, {(trained == 0).sum()} always wrong, "
             f"{((trained > 0) & (trained < 1)).sum()} depends on the network", "",
             f"{'subject':>7} {'n':>3} {'train':>7} {'val':>7}  when wrong in training, called"]
    for s in np.unique(users[claps]):
        mine = in_train & (train["subject"] == s)
        wrong = train["called"][mine & ~train["correct"]]
        lines.append(f"{s:7d} {(users[claps] == s).sum():3d} {percent(train['correct'][mine]):>7} "
                     f"{percent(val['correct'][in_val & (val['subject'] == s)]):>7}  "
                     f"{most_common(wrong, names)}")

    values = np.array([describe(tb) for tb in tables])
    groups = [("clap, recognised", claps[~missed]), ("clap, missed", claps[missed])]
    groups += [(names[c], np.flatnonzero(labels == c)) for c in RIVALS]
    lines += ["", "2. WHAT IS DIFFERENT ABOUT THEM (medians; training accuracy below 50% = missed)",
              f"{'':<17} {'n':>4} " + " ".join(f"{f:>15}" for f in FEATURES)]
    for label, rows in groups:
        middle = np.median(values[rows], axis=0) if len(rows) else np.full(len(FEATURES), np.nan)
        lines.append(f"{label:<17} {len(rows):4d} " + " ".join(f"{v:15.2f}" for v in middle))
    rank = [spearmanr(values[claps, f], trained).statistic for f in range(len(FEATURES))]
    lines.append(f"{'rank correlation':<22} " + " ".join(f"{r:15.2f}" for r in rank))
    lines.append("(of each feature with the training accuracy of the claps; the recordings of one "
                 "subject are alike, so only large values mean something)")

    maps = np.array([coarse_map(density(tb, 0, CROP_MS)) for tb in tables])
    rhythm = np.column_stack([[band_power(tb) for tb in tables], values[:, 6:]])
    val_claps = np.isin(users, np.unique(val["subject"])) & (labels == CLAPPING)
    lines += ["", "3. CAN A SIMPLE CLASSIFIER FIND THE CLAPS (logistic regression, 11 classes, "
                  "each subject predicted without training on it)",
              f"{'input':<22} {'all classes':>12} {'claps':>7} {'claps, val subjects':>20} "
              f"{'missed claps':>13}  when wrong, claps are called"]
    for label, features in (("where (8x8 map)", maps), ("rhythm", rhythm),
                            ("where + rhythm", np.column_stack([maps, rhythm]))):
        # C is fixed, not tuned on these recordings
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
        guess = cross_val_predict(model, features, labels, groups=users, cv=LeaveOneGroupOut())
        wrong = guess[(labels == CLAPPING) & (guess != CLAPPING)]
        lines.append(f"{label:<22} {percent(guess == labels):>12} "
                     f"{percent(guess[claps] == CLAPPING):>7} "
                     f"{percent(guess[val_claps] == CLAPPING):>20} "
                     f"{percent(guess[claps[missed]] == CLAPPING):>13}  {most_common(wrong, names)}")
    lines.append(f"{'the network, val':<22} {percent(val['correct']):>12} {'':>7} "
                 f"{percent(val['correct'][in_val]):>20}")

    images = np.array([density(tables[i], 0, CROP_MS) for i in claps])
    subjects = np.unique(users[claps])
    per_subject = [trained[users[claps] == s].mean() for s in subjects]
    sheet(args.out / "subjects.png",
          "Hand clapping: mean input per subject (square root scale), training accuracy",
          [images[users[claps] == s].mean(axis=0) for s in subjects],
          [f"subject {s}, {100 * a:.0f}% right" for s, a in zip(subjects, per_subject)],
          ["red" if a < 0.5 else "black" for a in per_subject], 6)
    for file, title, mask in (("missed.png", "Missed claps", missed),
                              ("recognised.png", "Recognised claps", ~missed)):
        if mask.any():
            picked = np.flatnonzero(mask)
            sheet(args.out / file, f"{title} (square root scale), and what they are mostly called",
                  images[picked],
                  [f"s{users[claps[i]]}: {names[np.bincount(called[i], minlength=NUM_CLASSES).argmax()]}"
                   for i in picked], ["black"] * len(picked), 8)

    colours = ["tab:green", "tab:red"] + ["tab:grey"] * len(RIVALS)
    fig, axes = plt.subplots(3, 3, figsize=(21, 16))
    rng = np.random.default_rng(0)
    for f, (ax, feature) in enumerate(zip(axes.flat, FEATURES)):
        for g, ((_, rows), colour) in enumerate(zip(groups, colours)):
            if len(rows) == 0:
                continue
            ax.scatter(g + rng.uniform(-0.25, 0.25, len(rows)), values[rows, f], s=14,
                       color=colour, alpha=0.5)
            ax.hlines(np.median(values[rows, f]), g - 0.35, g + 0.35, color="black", lw=2.5)
        ax.set_title(feature, fontsize=16)
        ax.set_xticks(range(len(groups)),
                      [f"{label.replace(', ', chr(10)).replace('Air ', 'Air' + chr(10))}"
                       for label, _ in groups], fontsize=11)
        ax.tick_params(axis="y", labelsize=12)
    fig.suptitle("One dot per recording, bar = median", fontsize=20)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(args.out / "features.png", dpi=110)
    plt.close(fig)

    text = "\n".join(lines)
    (args.out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"Figures in {args.out}")


if __name__ == "__main__":
    main()
