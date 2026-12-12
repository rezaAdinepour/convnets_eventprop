"""Does a trained network use the timing of the spikes, or only where and how many they are?

    python timing_test.py RUN_DIR [RUN_DIR ...]

Scores the validation recordings of each run with two kinds of changed input. Both keep every
spike at its place and their number; nothing is trained.

  jitter S    every spike moves on its own by a Gaussian step of sd S ms. This blurs the rhythm.
              Of a 6 Hz rhythm (clapping) 64% is left at 25 ms, 17% at 50 ms and nothing at
              100 ms; of a 1 Hz movement (arm rotation) 95% is left at 50 ms and 45% at 200 ms.
  shuffle B   the trial is cut into blocks of B ms, put in random order. This breaks the rhythm
              too, but keeps the movement and the bursts of spikes inside each block.

A class that stays as good does not need the timing. A class that falls under jitter alone may
just miss the bursts that drive the neurons, because the network never saw blurred input; if it
also falls when the blocks are shuffled, it needs the order of events.

Runs with the same validation subjects are scored together. Scores are kept in --out, so an
interrupted call continues where it stopped. Takes ensemble.py about half a minute per score.

Files in --out: jitter.png, shuffle.png (accuracy per class), summary.txt, and one folder per
score with its readouts.npz and log.txt.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tonic.datasets import DVSGesture

from data import DATA_DIR, NUM_CLASSES, RESULTS_DIR
from ensemble import load_run_config
from margins import load_readouts, most_common
from plots import train_dir
from run import ROOT, environment

CLAPPING = 0
# (label, classes, colour)
CURVES = (("Hand clapping", (0,), "tab:orange"), ("Air drums", (8,), "tab:blue"),
          ("Air guitar", (9,), "tab:green"), ("Arm roll", (7,), "tab:red"),
          ("Other gestures", (10,), "tab:purple"), ("Hand waves (2)", (1, 2), "tab:brown"),
          ("Arm rotations (4)", (3, 4, 5, 6), "tab:grey"))


def score(work_dir, runs, option, data):
    """Readouts of one change of the input, from ensemble.py."""
    if not (work_dir / "readouts.npz").exists():
        print(f"{work_dir.name} ...", flush=True)
        command = [sys.executable, str(ROOT / "ensemble.py"), str(work_dir), *map(str, runs),
                   "--swa-epochs", "0", "--data", str(data.resolve()), *option]
        done = subprocess.run(command, env=environment(), text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "log.txt").write_text(done.stdout)
        if done.returncode != 0:
            raise SystemExit(f"{done.stdout[-3000:]}\nensemble.py failed, see {work_dir}/log.txt")
    return load_readouts(work_dir)


def figure(path, title, xlabel, sizes, correct, y):
    fig, ax = plt.subplots(figsize=(13, 8))
    x = np.arange(len(sizes) + 1)
    for label, classes, colour in CURVES:
        mask = np.isin(y, classes)
        ax.plot(x, [100 * c[mask].mean() for c in correct], "o-", lw=2.5, ms=8, color=colour,
                label=label)
    ax.plot(x, [100 * c.mean() for c in correct], "k--", lw=3, label="All classes")
    ax.set_xticks(x, ["unchanged"] + [f"{s} ms" for s in sizes], fontsize=14)
    ax.tick_params(axis="y", labelsize=14)
    ax.set_ylim(0, 103)
    ax.grid(axis="y", alpha=0.3)
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel("validation accuracy (%)", fontsize=15)
    ax.set_title(title, fontsize=17)
    ax.legend(fontsize=13, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--jitter", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    # from mild to strong: the shorter the blocks, the less order is left
    parser.add_argument("--shuffle", type=int, nargs="+", default=[500, 250, 100, 50, 25])
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "timing_test")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    folds = {}
    for run in (d.resolve() for d in args.run_dirs):
        subjects = load_run_config(train_dir(run), False)["val_subjects"]
        folds.setdefault("s" + "-".join(map(str, subjects)), []).append(run)
    # old scores must not be mixed with other runs
    used, record = {k: [str(r) for r in v] for k, v in folds.items()}, out / "runs.json"
    if record.exists() and json.loads(record.read_text()) != used:
        parser.error(f"{out} holds the scores of other runs; give another --out")
    record.write_text(json.dumps(used, indent=2) + "\n")

    conditions = [("unchanged", [])]
    conditions += [(f"jitter_{s}", ["--jitter-ms", str(s)]) for s in args.jitter]
    conditions += [(f"shuffle_{s}", ["--shuffle-ms", str(s)]) for s in args.shuffle]
    called = {}
    for name, option in conditions:
        parts = [score(out / f"{fold}_{name}", runs, option, args.data)
                 for fold, runs in folds.items()]
        y = np.concatenate([p["y"] for p in parts])
        called[name] = np.concatenate([p["p"].argmax(axis=1) for p in parts])
    correct = {name: c == y for name, c in called.items()}

    names = list(DVSGesture.classes)
    lines = [f"{len(y)} validation predictions, {len(args.run_dirs)} runs; accuracy in %"]
    for kind, sizes in (("jitter", args.jitter), ("shuffle", args.shuffle)):
        columns = ["unchanged"] + [f"{kind}_{s}" for s in sizes]
        lines += ["", f"{kind + ' (ms)':<24}" + f"{'none':>8}" + "".join(f"{s:>8}" for s in sizes)]
        rows = [("All classes", np.ones(len(y), dtype=bool))]
        rows += [(names[c], y == c) for c in range(NUM_CLASSES)]
        for label, mask in rows:
            lines.append(f"{label:<24}" + "".join(f"{100 * correct[c][mask].mean():8.1f}"
                                                  for c in columns))
        lines.append(f"{'same answer as unchanged':<24}" + "".join(
            f"{100 * (called[c] == called['unchanged']).mean():8.1f}" for c in columns))
        lines.append("claps called wrongly go mostly to: " + ", ".join(
            f"{c.split('_')[-1]} {most_common(called[c][(y == CLAPPING) & ~correct[c]], names)}"
            for c in columns))
        figure(out / f"{kind}.png",
               "Every spike moved on its own" if kind == "jitter" else "Blocks in random order",
               "sd of the jitter" if kind == "jitter" else "length of the blocks",
               sizes, [correct[c] for c in columns], y)
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"Figures in {out}")


if __name__ == "__main__":
    main()
