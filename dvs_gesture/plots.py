"""Summary and figures of training runs, saved in RUN_DIR/summary.txt and RUN_DIR/figures.

    python plots.py RUN_DIR [RUN_DIR ...]
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

LAST = 20  # epochs averaged for the summary


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def accuracy_lines(rows, split, name):
    total = int(rows[0][f"{split}_total"])
    correct = [int(r[f"{split}_correct"]) for r in rows]
    mean = np.mean(correct[-LAST:])
    best = int(np.argmax(correct))
    return [f"{name} at the last epoch: {100 * correct[-1] / total:.1f}%",
            f"{name}, mean of the last {min(LAST, len(rows))} epochs: "
            f"{100 * mean / total:.1f}%",
            f"{name}, best epoch: {100 * correct[best] / total:.1f}% "
            f"at epoch {rows[best]['epoch']}"]


def summary(run_dir):
    config = json.loads((run_dir / "run_config.json").read_text())
    rows = read_csv(run_dir / "metrics.csv")
    train = np.mean([int(r["train_correct"]) / int(r["train_total"]) for r in rows[-LAST:]])
    lines = [f"Run: {config.get('run') or run_dir.name}, seed {config['seed']}",
             f"Epochs: {len(rows)} of {config['epochs']}",
             f"Train accuracy, mean of the last {min(LAST, len(rows))} epochs: {100 * train:.1f}%"]
    if rows[0]["val_total"]:
        lines += accuracy_lines(rows, "val", "Validation")
    if rows[0].get("test_total"):
        # chosen on the test set, so only to compare with results reported that way
        lines += accuracy_lines(rows, "test", "Test")
    return "\n".join(lines)


def plot_training(rows, output):
    epoch = [int(r["epoch"]) for r in rows]
    fig, (acc, loss) = plt.subplots(1, 2, figsize=(9, 3.4))
    for split, label in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        if rows[0].get(f"{split}_total"):
            acc.plot(epoch, [100 * int(r[f"{split}_correct"]) / int(r[f"{split}_total"])
                             for r in rows], label=label)
    acc.set_ylabel("Accuracy (%)")
    acc.legend(frameon=False)
    loss.plot(epoch, [float(r["train_loss"]) for r in rows])
    loss.set_ylabel("Train loss")
    for ax in (acc, loss):
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_activity(rows, output, trial_ms, split, reg_target=None):
    """Spike rate of each layer over the epochs: mean, +-1 sd and 5th-95th percentile."""
    layers = list(dict.fromkeys(r["layer"] for r in rows))
    to_hz = 1000.0 / trial_ms
    fig, axes = plt.subplots(1, len(layers), figsize=(3.6 * len(layers), 3.4), squeeze=False)
    for ax, layer in zip(axes[0], layers):
        sel = [r for r in rows if r["layer"] == layer and r["split"] == split]
        epoch = np.array([float(r["epoch"]) for r in sel])
        mean = np.array([float(r["mean_per_neuron"]) for r in sel]) * to_hz
        sd = np.array([float(r["sd_across_neurons"]) for r in sel]) * to_hz
        ax.plot(epoch, mean, color="tab:blue")
        ax.fill_between(epoch, mean - sd, mean + sd, color="tab:blue", alpha=0.12)
        for p in ("p5_per_neuron", "p95_per_neuron"):
            ax.plot(epoch, [float(r[p]) * to_hz for r in sel], color="tab:blue",
                    linestyle="--", linewidth=0.7)
        if reg_target is not None:
            ax.axhline(reg_target * to_hz, color="black", linestyle=":", linewidth=1)
        ax.set_title(layer.capitalize())
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Spikes/s per neuron")
    handles = [Line2D([], [], color="tab:blue", label="Mean"),
               Patch(color="tab:blue", alpha=0.3, label="± 1 sd"),
               Line2D([], [], color="tab:blue", linestyle="--", linewidth=0.7,
                      label="5th–95th percentile")]
    if reg_target is not None:
        handles.append(Line2D([], [], color="black", linestyle=":", label="Regulariser target"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle(f"Spike rate per layer, {split} set")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output, dpi=200)
    plt.close(fig)


def make_figures(run_dir):
    run_dir = Path(run_dir).resolve()
    config = json.loads((run_dir / "run_config.json").read_text())
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)

    text = summary(run_dir)
    (run_dir / "summary.txt").write_text(text + "\n")
    print(text)

    plot_training(read_csv(run_dir / "metrics.csv"), out / "training_curves.png")
    spikes = read_csv(run_dir / "spikes.csv")
    split = next((s for s in ("validation", "test") if any(r["split"] == s for r in spikes)),
                 "train")
    plot_activity(spikes, out / "activity.png", config["example_timesteps"], split,
                  config.get("reg_target"))
    print(f"Figures in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    for run_dir in parser.parse_args().run_dirs:
        make_figures(run_dir)


if __name__ == "__main__":
    main()
