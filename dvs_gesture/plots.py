"""Figures and a short summary of training runs, saved in RUN_DIR/figures.

    python plots.py RUN_DIR [RUN_DIR ...]
"""
import argparse
import collections
import csv
import json
import pickle
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.optimize import linear_sum_assignment

PAPER = "Arfa et al."
REFERENCE = (Path(__file__).resolve().parent / "third_party" / "arfa2025"
             / "PTQ_time_window-1ms-snntorch_dvsgesture_model.pth")
LAYER_TITLES = {"conv1": "Conv1", "conv2": "Conv2", "conv3": "Conv3", "hidden": "Hidden",
                "output": "Output", "recurrent": "Recurrent"}
POLARITIES = ("OFF", "ON")
COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown")
LAST = 20


def train_dir(path):
    # older runs keep their files in RUN_DIR/train
    path = Path(path).resolve()
    return path / "train" if (path / "train" / "run_config.json").exists() else path


def load_config(run_dir):
    return json.loads((Path(run_dir) / "run_config.json").read_text())


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def layer_title(name):
    return LAYER_TITLES.get(name, name)


def run_label(config):
    kind = "Final" if config.get("train_all") else "Val. split"
    return f"{kind} (seed {config['seed']})"


def initial_label(config):
    return f"Initial (seed {config['seed']})"


def summary(run_dir):
    config = load_config(run_dir)
    rows = read_csv(run_dir / "metrics.csv")
    last = rows[-LAST:]
    train = np.mean([int(r["train_correct"]) / int(r["train_total"]) for r in last])
    lines = [f"Run: {config.get('run') or run_dir.name} ({run_label(config)})",
             f"Epochs: {len(rows)} of {config['epochs']}",
             f"Train accuracy, mean of the last {len(last)} epochs: {100 * train:.1f}%"]
    if rows[0]["val_total"]:
        total = int(rows[0]["val_total"])
        val = [int(r["val_correct"]) for r in rows]
        mean = np.mean(val[-LAST:])
        best = int(np.argmax(val))
        lines += [f"Validation, mean of the last {len(last)} epochs: {mean:.1f}/{total} "
                  f"({100 * mean / total:.1f}%)",
                  f"Best validation: {val[best]}/{total} at epoch {rows[best]['epoch']}"]
    if rows[0].get("test_total"):
        # the protocol of Arfa et al.: test after every epoch, the best epoch reported
        total = int(rows[0]["test_total"])
        test = [int(r["test_correct"]) for r in rows]
        mean = np.mean(test[-LAST:])
        best = int(np.argmax(test))
        lines += [f"Test at the last epoch: {test[-1]}/{total} ({100 * test[-1] / total:.1f}%)",
                  f"Test, mean of the last {len(last)} epochs: {mean:.1f}/{total} "
                  f"({100 * mean / total:.1f}%)",
                  f"Best test epoch (chosen on the test set, as Arfa et al.): {test[best]}/{total} "
                  f"({100 * test[best] / total:.1f}%) at epoch {rows[best]['epoch']}"]
    return "\n".join(lines)


def plot_training(run_dir, output):
    rows = read_csv(run_dir / "metrics.csv")
    epoch = [int(r["epoch"]) for r in rows]
    fig, (acc, loss) = plt.subplots(1, 2, figsize=(9, 3.4))
    acc.plot(epoch, [100 * int(r["train_correct"]) / int(r["train_total"]) for r in rows],
             label="Train")
    if rows[0]["val_total"]:
        acc.plot(epoch, [100 * int(r["val_correct"]) / int(r["val_total"]) for r in rows],
                 label="Validation")
    if rows[0].get("test_total"):
        acc.plot(epoch, [100 * int(r["test_correct"]) / int(r["test_total"]) for r in rows],
                 label="Test")
    acc.set_ylabel("Accuracy (%)")
    acc.legend(frameon=False)
    # empty for windowed readouts, where mlGeNN does not record the loss
    loss.plot(epoch, [float(r["train_loss"] or "nan") for r in rows])
    loss.set_ylabel("Train loss")
    for ax in (acc, loss):
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_activity(runs, output, trial_ms=4000.0, title="", reg_target=None, split="validation",
                  conv_target=None):
    # runs: {legend label: spikes.csv rows}
    first = next(iter(runs.values()))
    layers = list(dict.fromkeys(r["layer"] for r in first))
    to_hz = 1000.0 / trial_ms
    colors = dict(zip(runs, COLORS))
    has_sd = all(rows[0].get("sd_across_neurons") for rows in runs.values())
    fig, axes = plt.subplots(1, len(layers), figsize=(3.6 * len(layers), 3.4), squeeze=False)
    for ax, layer in zip(axes[0], layers):
        for label, rows in runs.items():
            sel = [r for r in rows if r["layer"] == layer and r["split"] == split]
            epoch = np.array([float(r["epoch"]) for r in sel])
            mean = np.array([float(r["mean_per_neuron"]) for r in sel]) * to_hz
            ax.plot(epoch, mean, color=colors[label])
            if has_sd:
                sd = np.array([float(r["sd_across_neurons"]) for r in sel]) * to_hz
                ax.fill_between(epoch, mean - sd, mean + sd, color=colors[label], alpha=0.12)
                for p in ("p5_per_neuron", "p95_per_neuron"):
                    ax.plot(epoch, [float(r[p]) * to_hz for r in sel], color=colors[label],
                            linestyle="--", linewidth=0.7)
        target = reg_target
        if conv_target is not None and layer.startswith("conv"):
            target = conv_target
        if target is not None:
            ax.axhline(target * to_hz, color="black", linestyle=":", linewidth=1)
        ax.set_title(layer_title(layer))
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Spikes/s per neuron")

    handles = ([Line2D([], [], color=colors[label], label=label) for label in runs]
               if len(runs) > 1 else [])
    base = "grey" if len(runs) > 1 else next(iter(colors.values()))
    handles.append(Line2D([], [], color=base, label="Mean"))
    if has_sd:
        handles += [Patch(color=base, alpha=0.3, label="± 1 sd"),
                    Line2D([], [], color=base, linestyle="--", linewidth=0.7,
                           label="5th–95th percentile")]
    if reg_target is not None:
        handles.append(Line2D([], [], color="black", linestyle=":", label="Regulariser target"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    if title:
        fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output, dpi=200)
    plt.close(fig)


def weight_change(run_dir):
    checkpoints = run_dir / "checkpoints"
    names = sorted(p.name[len("initial-"):-len("-weight.npy")]
                   for p in checkpoints.glob("initial-*-weight.npy"))
    rows = {}
    for c in names:
        initial = np.load(checkpoints / f"initial-{c}-weight.npy").ravel()
        norm = np.linalg.norm(initial)
        previous, rows[c] = initial, []
        epoch = 0
        while (checkpoints / f"{epoch}-{c}-weight.npy").exists():
            w = np.load(checkpoints / f"{epoch}-{c}-weight.npy").ravel()
            rows[c].append((epoch, np.linalg.norm(w - initial) / norm,
                            np.corrcoef(w, initial)[0, 1], w.std(),
                            np.linalg.norm(w - previous) / norm))
            previous = w
            epoch += 1
    return rows


def plot_weight_change(rows, output):
    titles = (r"$\Vert W - W_0 \Vert \, / \, \Vert W_0 \Vert$", r"corr$(W, W_0)$",
              r"sd$(W)$", r"$\Vert W_t - W_{t-1} \Vert \, / \, \Vert W_0 \Vert$")
    fig, axes = plt.subplots(1, len(titles), figsize=(3.8 * len(titles), 3.4))
    for c, values in rows.items():
        values = np.array(values)
        for i, ax in enumerate(axes):
            ax.plot(values[:, 0], values[:, i + 1], label=layer_title(c))
    for ax, title in zip(axes, titles):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[-1].set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_silent(rows, output):
    # EventProp gives a neuron no gradient from an example it does not spike in
    layers = list(dict.fromkeys(r["layer"] for r in rows))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for layer in layers:
        sel = [r for r in rows if r["layer"] == layer]
        ax.plot([int(r["epoch"]) for r in sel],
                [100 * float(r["zero_fraction"]) for r in sel], label=layer_title(layer))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("No gradient (% of neuron, example)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_tau(run_dir, output):
    rows = read_csv(run_dir / "tau.csv")
    layers = list(dict.fromkeys(r["layer"] for r in rows))
    last = max(int(r["epoch"]) for r in rows)
    fig, axes = plt.subplots(2, len(layers), figsize=(4.2 * len(layers), 6.4), squeeze=False)
    for col, layer in enumerate(layers):
        sel = [r for r in rows if r["layer"] == layer]
        epoch = [int(r["epoch"]) for r in sel]
        ax = axes[0, col]
        ax.plot(epoch, [float(r["p50"]) for r in sel], color="tab:blue", label="Median")
        ax.fill_between(epoch, [float(r["p5"]) for r in sel], [float(r["p95"]) for r in sel],
                        color="tab:blue", alpha=0.15, label="5th–95th percentile")
        ax.set_yscale("log")
        ax.set_title(layer_title(layer))
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax = axes[1, col]
        checkpoints = run_dir / "checkpoints"
        initial = np.load(checkpoints / f"initial-{layer}-tau_mem.npy").ravel()
        final = np.load(checkpoints / f"{last}-{layer}-tau_mem.npy").ravel()
        bins = np.geomspace(min(initial.min(), final.min()), max(initial.max(), final.max()), 40)
        ax.hist(initial, bins, color="grey", alpha=0.5, label="Initial")
        ax.hist(final, bins, color="tab:blue", alpha=0.6, label=f"Epoch {last}")
        ax.set_xscale("log")
        ax.set_xlabel("tau_mem (ms)")
    axes[0, 0].set_ylabel("tau_mem (ms)")
    axes[1, 0].set_ylabel("Neurons")
    axes[0, 0].legend(frameon=False)
    axes[1, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


STORAGE_DTYPES = {"FloatStorage": np.dtype("<f4"), "DoubleStorage": np.dtype("<f8"),
                  "IntStorage": np.dtype("<i4"), "LongStorage": np.dtype("<i8")}


def _rebuild_tensor(storage, offset, size, stride, *args):
    strides = [s * storage.itemsize for s in stride]
    return np.lib.stride_tricks.as_strided(storage[offset:], shape=size, strides=strides).copy()


class _Unpickler(pickle.Unpickler):
    # reads a PyTorch checkpoint without PyTorch, and only lets tensors through

    def __init__(self, file, archive, prefix):
        super().__init__(file)
        self.archive, self.prefix = archive, prefix

    def find_class(self, module, name):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor
        if module == "torch" and name in STORAGE_DTYPES:
            return STORAGE_DTYPES[name]
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed")

    def persistent_load(self, pid):
        _, dtype, key, _, numel = pid
        data = self.archive.read(f"{self.prefix}/data/{key}")
        return np.frombuffer(data, dtype=dtype, count=numel)


def load_state_dict(path):
    with zipfile.ZipFile(path) as archive:
        pkl = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
        prefix = pkl[:-len("/data.pkl")]
        with archive.open(pkl) as f:
            return _Unpickler(f, archive, prefix).load()


def paper_conv1(path=REFERENCE):
    # (out, in, kh, kw) -> (kh, kw, in, out)
    return np.moveaxis(load_state_dict(path)["0.weight"], (0, 1, 2, 3), (3, 2, 0, 1))


def cosine(a, b):
    a = a.reshape(-1, a.shape[-1])
    b = b.reshape(-1, b.shape[-1])
    a = a / np.linalg.norm(a, axis=0)
    b = b / np.linalg.norm(b, axis=0)
    return a.T @ b


def matched(a, b):
    similarity = cosine(a, b)
    rows, cols = linear_sum_assignment(-similarity)
    return similarity[rows, cols], cols


def plot_filter_pair(theirs, ours, our_name, path):
    values, order = matched(theirs, ours)
    n = theirs.shape[-1]
    fig = plt.figure(figsize=(n * 0.8 + 1.2, 4.6))
    grid = fig.add_gridspec(5, n, height_ratios=[1, 1, 0.3, 1, 1], left=0.09, right=0.99,
                            top=0.88, bottom=0.02, hspace=0.3, wspace=0.1)
    for group, (w, filters, first_row) in enumerate(((theirs, range(n), 0), (ours, order, 3))):
        for col, f in enumerate(filters):
            scale = np.abs(w[..., f]).max()
            for p in range(2):
                ax = fig.add_subplot(grid[first_row + p, col])
                ax.imshow(w[:, :, p, f] / scale, cmap="RdBu_r", vmin=-1, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                if col == 0:
                    ax.set_ylabel(POLARITIES[p], fontsize=8)
                if p == 0 and group == 1:
                    ax.set_title(f"{values[col]:.2f}", fontsize=7)
    fig.text(0.01, 0.68, PAPER, fontsize=10, va="center", rotation=90)
    fig.text(0.01, 0.22, f"Ours\n{our_name}", fontsize=10, va="center", ha="left",
             rotation=90, multialignment="center")
    fig.suptitle(f"Conv1 filters, matched one-to-one (mean cosine {values.mean():.2f})")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def make_figures(run_dir):
    run_dir = train_dir(run_dir)
    config = load_config(run_dir)
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)

    text = summary(run_dir)
    (run_dir / "summary.txt").write_text(text + "\n")
    print(text)

    plot_training(run_dir, out / "training_curves.png")
    spikes = read_csv(run_dir / "spikes.csv")
    split = next((s for s in ("validation", "test") if any(r["split"] == s for r in spikes)),
                 "train")
    plot_activity({run_label(config): spikes}, out / "activity.png",
                  config["example_timesteps"], f"Spike rate per layer, {split} set",
                  config.get("reg_target"), split, config.get("reg_target_conv"))
    if (run_dir / "adjoint_limits.csv").exists():
        plot_silent(read_csv(run_dir / "adjoint_limits.csv"), out / "silent_gradients.png")
    plot_weight_change(weight_change(run_dir), out / "weight_change.png")
    if (run_dir / "tau.csv").exists():
        plot_tau(run_dir, out / "tau.png")

    epochs = len(read_csv(run_dir / "metrics.csv"))
    ours = np.load(run_dir / "checkpoints" / f"{epochs - 1}-conv1-weight.npy")
    theirs = paper_conv1()
    if ours.size == theirs.size:
        plot_filter_pair(theirs, ours.reshape(theirs.shape), run_label(config),
                         out / "conv1_filters.png")
    print(f"Figures in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    for run_dir in parser.parse_args().run_dirs:
        make_figures(run_dir)


if __name__ == "__main__":
    main()
