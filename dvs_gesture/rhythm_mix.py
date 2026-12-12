"""Would the network gain from the rhythm it ignores (timing_test.py)? No network is trained.

    python rhythm_mix.py --val READOUTS_FOLD1 READOUTS_FOLD2    # folders from ensemble.py

For each fold a logistic regression learns the 11 classes from simple rhythm features of the
training subjects only. On the validation subjects its probabilities are mixed with those of
the network:  log p = log p_network + w log p_rhythm.

A second opinion can help just by being different, so the same is done with a regression on a
coarse spike map (where), which the network already uses. Rhythm is worth something if it adds
more than that.

The best w on the recordings it is scored on is flattering. The fair number takes the w that is
best on the other fold.

Inputs of the regressions:
  where        8x8 map of the spike counts
  rhythm       spectrum of the spike rate (1 Hz bands), regularity, modulation, left-right sync
  rhythm+      the same spectra for the left, right, upper and lower half of the gesture, and how
               well the halves move together

Files in --out: mix.png, summary.txt
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tonic.datasets import DVSGesture

from clapping import CLAPPING, SYNC_BIN_MS, band_power, coarse_map, describe
from data import CACHE_DIR, DATA_DIR, NUM_CLASSES, RESULTS_DIR
from input_stats import CROP_MS, density, load_training
from margins import load_readouts

WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
COLOURS = {"where": "tab:grey", "rhythm": "tab:orange", "rhythm+": "tab:red"}


def halves(table):
    """Spectra of the left, right, upper and lower half, and the correlation of each pair."""
    t, x, y, _ = table
    edges = np.arange(0, CROP_MS + SYNC_BIN_MS, SYNC_BIN_MS)
    out = []
    for position in (x, y):
        low = position < np.median(position)
        rates = []
        for mask in (low, ~low):
            out += band_power(tuple(column[mask] for column in table))
            rates.append(np.histogram(t[mask], edges)[0].astype(float))
        moving = rates[0].std() > 0 and rates[1].std() > 0
        out.append(np.corrcoef(rates[0], rates[1])[0, 1] if moving else 0.0)
    return out


def mixed(network, other, weight):
    """Predicted classes of log p_network + weight * log p_other."""
    return (np.log(network + 1e-12) + weight * np.log(other + 1e-12)).argmax(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val", type=Path, nargs=2, required=True,
                        help="readouts of two folds on their validation subjects")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "rhythm_mix")
    args = parser.parse_args()
    folds = [load_readouts(d.resolve()) for d in args.val]
    names = list(DVSGesture.classes)

    tables, labels, users, order = load_training(args.data, args.cache)
    row_of = {index: row for row, index in enumerate(order)}
    for fold in folds:
        fold["row"] = np.array([row_of.get(i, -1) for i in fold["index"]])
        if ((fold["row"] < 0).any() or (users[fold["row"]] != fold["subject"]).any()
                or (labels[fold["row"]] != fold["y"]).any()):
            parser.error("the readouts are not of the training set, or of another copy of it")
    if set(folds[0]["subject"]) & set(folds[1]["subject"]):
        parser.error("the two folds must have different validation subjects")
    args.out.mkdir(parents=True, exist_ok=True)

    rhythm = np.column_stack([[band_power(tb) for tb in tables],
                              [describe(tb)[6:] for tb in tables]])
    inputs = {"where": np.array([coarse_map(density(tb, 0, CROP_MS)) for tb in tables]),
              "rhythm": rhythm,
              "rhythm+": np.column_stack([rhythm, [halves(tb) for tb in tables]])}

    # probabilities of each regression for every prediction of the networks
    other = {}
    for source, features in inputs.items():
        other[source] = []
        for fold in folds:
            train = ~np.isin(users, np.unique(fold["subject"]))
            # C is fixed, not tuned on these recordings
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
            model.fit(features[train], labels[train])
            if not np.array_equal(model.classes_, np.arange(NUM_CLASSES)):
                raise SystemExit("A class is missing in the training subjects")
            other[source].append(model.predict_proba(features)[fold["row"]])

    y = np.concatenate([f["y"] for f in folds])
    runs = [(i, r) for i, f in enumerate(folds) for r in np.unique(f["run"])]
    run_masks = [np.concatenate([(f["run"] == r) & (i == k) for k, f in enumerate(folds)])
                 for i, r in runs]
    network = np.concatenate([f["p"].argmax(axis=1) for f in folds]) == y

    def right(source, weights):
        """Which predictions are right, with one weight per fold."""
        return np.concatenate([mixed(f["p"], other[source][i], weights[i]) == f["y"]
                               for i, f in enumerate(folds)])

    def gains(correct):
        """Recordings gained by each run."""
        return [int(correct[m].sum()) - int(network[m].sum()) for m in run_masks]

    lines = [f"{len(y)} validation predictions of {len(runs)} runs; the network alone "
             f"{100 * network.mean():.1f}%, clapping {100 * network[y == CLAPPING].mean():.1f}%", "",
             "1. THE REGRESSIONS ALONE (trained on the other subjects)",
             f"{'':<9} {'all':>6} {'clapping':>9} {'right where the network is wrong':>33}"]
    for source in inputs:
        alone = np.concatenate([p.argmax(axis=1) for p in other[source]]) == y
        claps = 100 * alone[y == CLAPPING].mean()
        lines.append(f"{source:<9} {100 * alone.mean():5.1f}% {claps:8.1f}% "
                     f"{100 * alone[~network].mean():32.1f}%")

    lines += ["",
              "2. MIXED WITH THE NETWORK, SAME WEIGHT IN BOTH FOLDS (all classes / clapping, %)",
              f"{'weight':<9}" + "".join(f"{w:>15g}" for w in WEIGHTS)]
    curves = {}
    for source in inputs:
        scores = [right(source, (w, w)) for w in WEIGHTS]
        curves[source] = [(100 * s.mean(), 100 * s[y == CLAPPING].mean()) for s in scores]
        lines.append(f"{source:<9}" + "".join(f"{f'{a:.1f} / {c:.1f}':>15}"
                                              for a, c in curves[source]))

    lines += ["", "3. FAIR: THE WEIGHT THAT IS BEST ON THE OTHER FOLD",
              f"{'':<9} {'weights':>12} {'all':>7} {'clapping':>9} {'mean gain':>10}  "
              "gain per run (recordings): "
              + ", ".join(f"{args.val[i].name}/{r}" for i, r in runs)]
    fair = {}
    for source in inputs:
        # accuracy of every weight in each fold; max takes the smallest weight among equals
        score = [[(mixed(f["p"], other[source][i], w) == f["y"]).mean() for w in WEIGHTS]
                 for i, f in enumerate(folds)]
        weights = [WEIGHTS[int(np.argmax(score[1 - i]))] for i in range(2)]
        fair[source] = right(source, weights)
        gain = gains(fair[source])
        lines.append(f"{source:<9} {' / '.join(f'{w:g}' for w in weights):>12} "
                     f"{100 * fair[source].mean():6.1f}% "
                     f"{100 * fair[source][y == CLAPPING].mean():8.1f}% {np.mean(gain):+10.2f}  "
                     + ", ".join(f"{g:+d}" for g in gain))

    lines += ["", "Per class with the fair weights (%)",
              f"{'':<16} {'network':>8}" + "".join(f"{s:>9}" for s in inputs)]
    for c in range(NUM_CLASSES):
        mask = y == c
        lines.append(f"{names[c]:<16} {100 * network[mask].mean():8.1f}"
                     + "".join(f"{100 * fair[s][mask].mean():9.1f}" for s in inputs))

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    x = np.arange(len(WEIGHTS))
    for k, (ax, title) in enumerate(zip(axes, ("All classes", "Hand clapping"))):
        for source in inputs:
            ax.plot(x, [point[k] for point in curves[source]], "o-", lw=3, ms=9,
                    color=COLOURS[source], label=f"network + {source}")
        ax.axhline(curves["where"][0][k], color="black", ls="--", lw=2, label="network alone")
        ax.set_xticks(x, [f"{w:g}" for w in WEIGHTS], fontsize=14)
        ax.tick_params(axis="y", labelsize=14)
        ax.grid(axis="y", alpha=0.3)
        ax.set_xlabel("weight of the second classifier", fontsize=15)
        ax.set_ylabel("validation accuracy (%)", fontsize=15)
        ax.set_title(title, fontsize=18)
    axes[0].legend(fontsize=14)
    fig.tight_layout()
    fig.savefig(args.out / "mix.png", dpi=120)
    plt.close(fig)

    text = "\n".join(lines)
    (args.out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"Figures in {args.out}")


if __name__ == "__main__":
    main()
