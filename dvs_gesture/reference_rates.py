"""Spike activity of the surrogate-gradient network of Arfa et al. (2025), next to ours.

Runs in the PyTorch environment of the reference reproduction (torch, snntorch, brevitas, tonic,
matplotlib), not in the mlGeNN one:

    python reference_rates.py --checkpoint ptq qat --subjects 21 22 23 \
        --examples EXPERIMENTS/margins/examples.csv --ours EXPERIMENTS/dvs_gesture_..._regup_21-23

The network is rebuilt layer for layer as in the authors' PTQ/QAT training scripts and the
checkpoint loaded into it (strictly, so every weight and neuron setting must fit):
  input 32x32x2 (Denoise 10 ms, Downsample 1/4, 1 ms count frames over the whole recording)
  conv1 5x5 stride 2 -> 15x15x16, conv2 3x3 -> 15x15x16, sum pool 2x2, conv3 3x3 -> 7x7x8,
  sum pool 2x2, hidden 256, output 11; snnTorch Leaky everywhere (beta 0.93 per 1 ms, threshold 1,
  subtract reset), the class is the output neuron with the most spikes.
  ptq: PTQ/SpiNNaker2 checkpoint (= third_party/arfa2025), float weights; the one Jamie uses.
  qat: QAT/Training checkpoint, brevitas 8-bit weights.

The recordings are the training recordings of --subjects. The authors trained on all training
subjects, so for their network these are training data: their spike rates are fine to compare,
their accuracy and margins here are not a held-out result. --test uses the test set instead, and
is only for when the test set has been cleared for this.

Files in --out:
  activity.csv              per checkpoint, window (whole recording, first 4 s) and layer: spikes
                            per neuron per second (mean over recordings, then mean, sd and
                            percentiles across neurons), silent neurons, most spikes in a recording
  rates_by_layer_<w>.png    the same per layer, next to our runs (--ours, last epoch, validation)
  rate_histograms_<w>.png   distribution of the per-neuron rates of each layer
  output_counts.png         output spikes: true class against the best other class, and the margin
  per_recording.csv         every recording: length, spikes per layer, output counts, prediction
  per_recording_counts_<checkpoint>_<w>.npz  spikes of every neuron in every recording, with the
                            gestures and subjects, for selectivity.py
  NN_<kind>_<class>_sSS/    for every recording of --examples (margins.py): rasters.png,
                            rasters_sorted.png, spike_rate.png, spike_counts.png, output.png, as
                            rasters.py draws ours (the dashed line marks the end of our 4 s trial)
  density_maps_<class>.png  spikes per pixel of input, conv1, conv2, conv3 (before pooling)
"""
import argparse
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import snntorch as snn
import torch
import torch.nn as nn
import torch.nn.functional as F
from snntorch import utils
from tonic import transforms
from tonic.datasets import DVSGesture

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DVS_GESTURE_DATA", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("DVS_GESTURE_RESULTS", ROOT / "results"))
REFERENCE_REPO = Path(os.environ.get(
    "ARFA_REPO", ROOT.parents[1] / "deep-snn-deployment-on-spinnaker2-single-chip-using-nir"))
CHECKPOINTS = {
    "ptq": ROOT / "third_party" / "arfa2025" / "PTQ_time_window-1ms-snntorch_dvsgesture_model.pth",
    "qat": REFERENCE_REPO / "QAT" / "Training" / "QAT_time_window-1ms-snntorch_dvsgesture_model.pth",
}
LABELS = {"ptq": "Arfa et al., PTQ", "qat": "Arfa et al., QAT"}

BETA = 0.93
NUM_CLASSES = 11
SENSOR = (32, 32, 2)
BIN_MS = 1
OUR_TRIAL_S = 4.0
# position of each snnTorch Leaky in the authors' nn.Sequential, and the layer shape (H, W, C)
LEAKY = {"conv1": 1, "conv2": 3, "conv3": 6, "hidden": 10, "output": 12}
SHAPES = {"input": (32, 32, 2), "conv1": (15, 15, 16), "conv2": (15, 15, 16), "conv3": (7, 7, 8),
          "hidden": (256,), "output": (11,)}
SPIKING = tuple(LEAKY)
SPIKE_COLOUR = "darkorange"
NETWORK_COLOURS = ("tab:blue", "tab:green", "tab:purple", "tab:red", "tab:brown", "tab:olive")
RATE_BIN_MS = 20
FLOOR_HZ = 0.1
WINDOWS = {"whole": None, "first4s": int(OUR_TRIAL_S * 1000 / BIN_MS)}
WINDOW_TITLES = {"whole": "whole recording", "first4s": "first 4 s (our trial)"}


class SumPool2d(nn.Module):
    """sinabs SumPool2d(kernel_size=(2, 2)): sum over 2x2 windows, stride 2, no padding."""

    def forward(self, x):
        return F.avg_pool2d(x, 2) * 4


def build_network(quantised):
    if quantised:
        import brevitas.nn as qnn

        def conv(i, o, **k):
            return qnn.QuantConv2d(i, o, bias=False, weight_bit_width=8, **k)

        def dense(i, o):
            return qnn.QuantLinear(i, o, bias=False, weight_bit_width=8)
    else:
        def conv(i, o, **k):
            return nn.Conv2d(i, o, bias=False, **k)

        def dense(i, o):
            return nn.Linear(i, o, bias=False)

    def leaky(**k):
        return snn.Leaky(beta=BETA, init_hidden=True, **k)

    return nn.Sequential(
        conv(2, 16, kernel_size=5, stride=2, padding=1), leaky(),
        conv(16, 16, kernel_size=3, stride=1, padding=1), leaky(),
        SumPool2d(),
        conv(16, 8, kernel_size=3, stride=1, padding=1), leaky(),
        SumPool2d(),
        nn.Flatten(),
        dense(8 * 3 * 3, 256), leaky(),
        dense(256, NUM_CLASSES), leaky(output=True))


def load_network(name, device):
    path = CHECKPOINTS[name]
    net = build_network(quantised=(name == "qat"))
    state = torch.load(path, map_location="cpu")
    net.load_state_dict(state, strict=True)
    for layer, i in LEAKY.items():
        neuron = net[i]
        print(f"{name} {layer}: beta {float(neuron.beta):.3f}, threshold "
              f"{float(neuron.threshold):.3f}, reset {int(neuron.reset_mechanism_val)} "
              f"(0 = subtract)")
    return net.to(device).eval()


def reference_frames(dataset, index):
    """The authors' input: Denoise 10 ms, Downsample 1/4, 1 ms count frames (T, 2, 32, 32)."""
    transform = transforms.Compose([
        transforms.Denoise(filter_time=10000),
        transforms.Downsample(spatial_factor=0.25),
        transforms.ToFrame(sensor_size=SENSOR, time_window=BIN_MS * 1000)])
    events, label = dataset[index]
    return transform(events).astype(np.float32), label


@torch.no_grad()
def run_batch(net, frames, device):
    """Spikes of every layer, as (times in ms, ids in (H, W, C) order), and output voltages."""
    lengths = [len(f) for f in frames]
    steps = max(lengths)
    x = torch.zeros((steps, len(frames), 2, 32, 32), device=device)
    for b, f in enumerate(frames):
        x[:len(f), b] = torch.from_numpy(f).to(device)
    recorded = {layer: [] for layer in LEAKY}
    voltage = []

    def hook(layer):
        def record(module, args, output):
            if layer == "output":
                spikes, mem = output
                voltage.append(mem.detach())
            else:
                spikes = output
            recorded[layer].append(spikes.detach() > 0)
        return record

    handles = [net[i].register_forward_hook(hook(layer)) for layer, i in LEAKY.items()]
    try:
        utils.reset(net)
        for t in range(steps):
            net(x[t])
    finally:
        for h in handles:
            h.remove()

    # (steps, batch, ...) on the CPU, one layer at a time to keep the GPU memory down
    stacked = {}
    for layer in LEAKY:
        stacked[layer] = torch.stack(recorded[layer]).cpu().numpy()
        recorded[layer] = None
    voltage = torch.stack(voltage).cpu().numpy()

    results = []
    for b, length in enumerate(lengths):
        layers = {}
        frame = frames[b]
        t, p, yy, xx = np.nonzero(frame)
        counts = frame[t, p, yy, xx].astype(int)
        # one raster mark per event; ids in (H, W, C) order as in rasters.py
        layers["input"] = (np.repeat(t, counts) * BIN_MS * 1.0,
                           np.repeat((yy * 32 + xx) * 2 + p, counts), SHAPES["input"])
        for layer in LEAKY:
            s = stacked[layer][:length, b]
            if s.ndim == 4:  # (T, C, H, W)
                t, c, h, w = np.nonzero(s)
                ids = (h * s.shape[3] + w) * s.shape[1] + c
            else:  # (T, N)
                t, ids = np.nonzero(s)
            layers[layer] = (t * BIN_MS * 1.0, ids, SHAPES[layer])
        results.append((layers, voltage[:length, b]))
    return results


def neuron_counts(layers, window):
    """Spikes of every neuron in the window (None: whole recording)."""
    counts = {}
    for layer, (times, ids, shape) in layers.items():
        keep = times < window * BIN_MS if window is not None else slice(None)
        counts[layer] = np.bincount(ids[keep], minlength=int(np.prod(shape)))
    return counts


def activity_stats(counts, seconds):
    """counts (recordings, neurons), seconds per recording: rates in spikes per neuron per s."""
    rates = counts / seconds[:, None]
    per_neuron = rates.mean(axis=0)
    p5, p50, p95 = np.percentile(per_neuron, (5, 50, 95))
    return dict(mean_hz=per_neuron.mean(), sd_hz=per_neuron.std(), p5_hz=p5, p50_hz=p50,
                p95_hz=p95, silent_fraction=np.mean(counts.sum(axis=0) == 0),
                max_spikes_in_recording=int(counts.max()),
                mean_spikes_per_neuron=counts.mean())


def read_ours(run_dir):
    """Our run's last epoch on validation, from spikes.csv, in spikes per neuron per second."""
    import json
    config = json.loads((run_dir / "run_config.json").read_text())
    trial_s = (config.get("crop_ms") or config.get("trial_ms") or 4000) / 1000.0
    with open(run_dir / "spikes.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "validation"]
    last = max(int(r["epoch"]) for r in rows)
    stats = {}
    for r in rows:
        if int(r["epoch"]) != last:
            continue
        stats[r["layer"]] = dict(
            mean_hz=float(r["mean_per_neuron"]) / trial_s,
            sd_hz=float(r["sd_across_neurons"]) / trial_s,
            p5_hz=float(r["p5_per_neuron"]) / trial_s, p50_hz=float(r["p50_per_neuron"]) / trial_s,
            p95_hz=float(r["p95_per_neuron"]) / trial_s,
            silent_fraction=float(r["silent_fraction"]))
    return f"ours, {run_dir.name.split('_', 4)[-1]} (epoch {last})", config.get("val_subjects"), stats


def save(fig, path, title):
    fig.suptitle(title, fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_rates_by_layer(path, title, networks):
    """networks: {label: {layer: stats}}; per layer mean (dot), +-1 sd (box), p5-p95 (line)."""
    layers = [l for l in SPIKING if any(l in s for s in networks.values())]
    fig, axes = plt.subplots(1, len(layers), figsize=(5.2 * len(layers), 7.5), squeeze=False)
    labels = list(networks)
    colours = dict(zip(labels, NETWORK_COLOURS))
    for ax, layer in zip(axes[0], layers):
        for k, label in enumerate(labels):
            s = networks[label].get(layer)
            if s is None:
                continue
            ax.vlines(k, s["p5_hz"], s["p95_hz"], color=colours[label], lw=1.5)
            ax.add_patch(plt.Rectangle((k - 0.22, max(s["mean_hz"] - s["sd_hz"], 0)), 0.44,
                                       s["mean_hz"] + s["sd_hz"] - max(s["mean_hz"] - s["sd_hz"], 0),
                                       color=colours[label], alpha=0.25))
            ax.plot(k, s["mean_hz"], "o", color=colours[label], ms=10)
            ax.annotate(f"{s['mean_hz']:.1f} Hz\n{100 * s['silent_fraction']:.0f}% silent",
                        (k, s["p95_hz"]), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=11)
        ax.set_xticks(range(len(labels)), [l.replace(", ", ",\n") for l in labels],
                      rotation=30, ha="right", fontsize=11)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        top = max(max(s[layer]["p95_hz"], s[layer]["mean_hz"] + s[layer]["sd_hz"])
                  for s in networks.values() if layer in s)
        # room above the highest line for its label
        ax.set_ylim(0, 1.25 * max(top, 1e-3))
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(layer, fontsize=16)
        ax.tick_params(axis="y", labelsize=12)
    axes[0, 0].set_ylabel("spikes per neuron per second", fontsize=14)
    save(fig, path, title + "\ndot: mean over neurons, box: +-1 sd across neurons, "
         "line: 5th-95th percentile")


def plot_rate_histograms(path, title, per_neuron):
    """per_neuron: {network label: {layer: rate of every neuron}}. Log axis, so that our rates
    (a few Hz) and theirs (up to 1000 Hz) fit on one; silent neurons are put at FLOOR_HZ."""
    fig, axes = plt.subplots(len(SPIKING), 1, figsize=(15, 4.2 * len(SPIKING)))
    colours = dict(zip(per_neuron, NETWORK_COLOURS))
    bins = np.logspace(np.log10(FLOOR_HZ), np.log10(1000.0), 61)
    for ax, layer in zip(axes, SPIKING):
        for label, rates in per_neuron.items():
            if layer not in rates:
                continue
            r = np.asarray(rates[layer], dtype=float)
            ax.hist(np.clip(r, FLOOR_HZ, None), bins=bins, weights=np.full(len(r), 1.0 / len(r)),
                    color=colours[label], alpha=0.45,
                    label=f"{label}: median {np.median(r):.1f} Hz, {100 * np.mean(r == 0):.0f}% silent")
        ax.set_xscale("log")
        ax.set_title(layer, fontsize=15, loc="left")
        ax.set_ylabel("fraction of neurons", fontsize=13)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=12, frameon=False, loc="upper left")
    axes[-1].set_xlabel(f"spikes per neuron per second (mean over recordings; silent neurons at "
                        f"{FLOOR_HZ} Hz)", fontsize=13)
    save(fig, path, title)


def plot_output_counts(path, title, outputs):
    """outputs: {label: list of (output counts per class, true class)}"""
    fig, axes = plt.subplots(len(outputs), 2, figsize=(18, 6.5 * len(outputs)), squeeze=False)
    for (ax_counts, ax_margin), (label, rows) in zip(axes, outputs.items()):
        true = np.array([c[t] for c, t in rows])
        other = np.array([np.delete(c, t).max() for c, t in rows])
        top = np.array([np.sort(c)[-1] for c, _ in rows])
        second = np.array([np.sort(c)[-2] for c, _ in rows])
        right = np.array([np.argmax(c) == t for c, t in rows])
        edges = np.linspace(0, max(true.max(), other.max(), 1) + 1, 50)
        ax_counts.hist(true, bins=edges, color="tab:blue", alpha=0.55, label="true class")
        ax_counts.hist(other, bins=edges, color="tab:red", alpha=0.55, label="best other class")
        ax_counts.set_xlabel("output spikes in the recording", fontsize=13)
        ax_counts.set_ylabel("recordings", fontsize=13)
        ax_counts.set_title(f"{label}: {100 * right.mean():.1f}% right ({len(rows)} recordings)",
                            fontsize=15, loc="left")
        ax_counts.legend(fontsize=12, frameon=False)
        margin = (top - second) / np.maximum(top, 1)
        edges = np.linspace(0, 1, 26)
        ax_margin.hist(margin[right], bins=edges, color="tab:blue", alpha=0.55, label="right")
        ax_margin.hist(margin[~right], bins=edges, color="tab:red", alpha=0.75, label="wrong")
        ax_margin.set_xlabel("margin: (first - second) / first, output spikes", fontsize=13)
        ax_margin.set_ylabel("recordings", fontsize=13)
        ax_margin.legend(fontsize=12, frameon=False)
        for ax in (ax_counts, ax_margin):
            ax.tick_params(labelsize=12)
    save(fig, path, title)


def by_channel(ids, shape):
    """Raster row of each neuron, so that the neurons of one channel are next to each other."""
    if len(shape) == 1:
        return ids
    height, width, channels = shape
    pixel, channel = np.divmod(ids, channels)
    return channel * height * width + pixel


def pixel_counts(ids, shape):
    counts = np.bincount(ids, minlength=int(np.prod(shape)))
    return counts.reshape(shape).sum(axis=2)


def mark_our_trial(ax, end):
    if end > OUR_TRIAL_S:
        ax.axvline(OUR_TRIAL_S, color="black", ls="--", lw=1)


def by_count(ids, neurons):
    """Raster row of each neuron, busiest neuron first, and the spike counts in that order."""
    counts = np.bincount(ids, minlength=neurons)
    order = np.argsort(-counts, kind="stable")
    rank = np.empty(neurons, dtype=int)
    rank[order] = np.arange(neurons)
    return rank[ids], counts[order]


def count_summary(counts):
    """counts sorted busiest first: neurons with spikes, and how the spikes are shared."""
    neurons, total = len(counts), counts.sum()
    active = int((counts > 0).sum())
    half = int(np.searchsorted(np.cumsum(counts), total / 2)) + 1 if total else 0
    return active, (f"{100 * (1 - active / neurons):.0f}% silent, half of the spikes from "
                    f"{100 * half / neurons:.1f}% of the neurons")


def plot_rasters(path, title, layers, end, sort=False):
    """sort: rows by spike count in the recording, busiest first (dashed line: silent below)."""
    height = 6.0
    fig, axes = plt.subplots(len(layers), 1, figsize=(22, height * len(layers)), sharex=True)
    for ax, (name, (times, ids, shape)) in zip(axes, layers.items()):
        neurons = int(np.prod(shape))
        size = max(0.85 * height * 72 / neurons, 0.55)
        rows = by_count(ids, neurons)[0] if sort else by_channel(ids, shape)
        ax.plot(times / 1000.0, rows, ls="", marker="|", markersize=size,
                markeredgewidth=0.55, color=SPIKE_COLOUR)
        ax.set_ylim(neurons, 0)
        ax.set_xlim(0, end)
        mark_our_trial(ax, end)
        unit = "events" if name == "input" else "spikes"
        heading = f"{name}: {len(ids)} {unit}, {len(ids) / neurons:.1f} per neuron"
        if sort:
            active, shared = count_summary(by_count(ids, neurons)[1])
            if active < neurons:
                ax.axhline(active, color="grey", ls="--", lw=1)
            ax.set_ylabel("neuron, busiest first", fontsize=14)
            heading += f"; {shared}"
            if end > OUR_TRIAL_S:
                first = np.bincount(ids[times < OUR_TRIAL_S * 1000.0], minlength=neurons)
                heading += f" (first 4 s: {100 * np.mean(first == 0):.0f}% silent)"
        elif len(shape) == 3:
            block = shape[0] * shape[1]
            step = max(shape[2] // 12, 1)
            ax.set_yticks((np.arange(0, shape[2], step) + 0.5) * block, range(0, shape[2], step))
            ax.set_ylabel("channel", fontsize=14)
        else:
            ax.set_ylabel("class" if name == "output" else "neuron", fontsize=14)
        ax.set_title(heading, fontsize=15, loc="left")
        ax.tick_params(labelsize=12, labelbottom=True)
    axes[-1].set_xlabel("time (s)", fontsize=14)
    save(fig, path, title)


def plot_rates(path, title, layers, end):
    fig, axes = plt.subplots(len(layers), 1, figsize=(22, 3.6 * len(layers)), sharex=True)
    edges = np.arange(0.0, end + RATE_BIN_MS / 2000.0, RATE_BIN_MS / 1000.0)
    for ax, (name, (times, ids, shape)) in zip(axes, layers.items()):
        counts, _ = np.histogram(times / 1000.0, edges)
        rate = counts / np.prod(shape) / (RATE_BIN_MS / 1000.0)
        ax.plot((edges[:-1] + edges[1:]) / 2, rate, color=SPIKE_COLOUR, lw=1.8)
        ax.set_xlim(0, end)
        ax.set_ylim(bottom=0)
        mark_our_trial(ax, end)
        ax.grid(alpha=0.3)
        ax.set_ylabel("Hz per neuron", fontsize=14)
        ax.set_title(f"{name}: mean {len(ids) / np.prod(shape) / end:.1f} Hz", fontsize=15,
                     loc="left")
        ax.tick_params(labelsize=12, labelbottom=True)
    axes[-1].set_xlabel("time (s)", fontsize=14)
    save(fig, path, title)


def plot_counts(path, title, layers):
    fig, axes = plt.subplots(len(layers), 1, figsize=(22, 3.6 * len(layers)))
    for ax, (name, (_, ids, shape)) in zip(axes, layers.items()):
        if len(shape) == 3:
            counts, label = np.bincount(ids % shape[2], minlength=shape[2]), "channel"
            ax.set_xticks(range(shape[2]), ("OFF", "ON") if name == "input" else None)
        elif name == "output":
            counts, label = np.bincount(ids, minlength=shape[0]), "class"
        else:
            counts = np.sort(np.bincount(ids, minlength=shape[0]))[::-1]
            label = "neuron, sorted by spike count"
        ax.bar(np.arange(len(counts)), counts, color=SPIKE_COLOUR,
               width=0.8 if len(shape) == 3 or name == "output" else 1.0)
        ax.margins(x=0.01)
        ax.set_xlabel(label, fontsize=13)
        ax.set_ylabel("spikes", fontsize=14)
        ax.set_title(name, fontsize=15, loc="left")
        ax.tick_params(labelsize=12)
    save(fig, path, title)


def plot_output(path, title, layers, voltage, true, predicted, second, names):
    """Output voltages, output spikes so far per class (the answer if stopped there), final."""
    colours = {second: "tab:green", predicted: "tab:red", true: "tab:blue"}
    order = [c for c in range(NUM_CLASSES) if c not in colours] + list(colours)
    role = {second: "second", predicted: "called", true: "true"}
    if predicted == true:
        role[true] = "true, called"
    elif second == true:
        role[true] = "true, second"
    times, ids, _ = layers["output"]
    steps = len(voltage)
    cumulative = np.zeros((steps, NUM_CLASSES))
    np.add.at(cumulative, (times.astype(int) // BIN_MS, ids), 1)
    cumulative = np.cumsum(cumulative, axis=0)
    t = np.arange(steps) * BIN_MS / 1000.0
    fig, axes = plt.subplots(3, 1, figsize=(22, 22), height_ratios=(3, 3, 2))
    for ax, values, label in ((axes[0], voltage, "output membrane"),
                              (axes[1], cumulative, "output spikes so far")):
        for c in order:
            ax.plot(t, values[:, c], color=colours.get(c, "lightgrey"),
                    lw=1.8 if c in colours else 1.0,
                    label=f"{names[c]} ({role[c]})" if c in colours else None)
        ax.set_xlim(0, t[-1])
        mark_our_trial(ax, t[-1])
        ax.grid(alpha=0.3)
        ax.set_xlabel("time (s)", fontsize=14)
        ax.set_ylabel(label, fontsize=14)
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.1), ncols=3, fontsize=14, frameon=False)
    axes[2].bar(range(NUM_CLASSES), cumulative[-1],
                color=[colours.get(c, "lightgrey") for c in range(NUM_CLASSES)])
    axes[2].set_xticks(range(NUM_CLASSES), names, rotation=20)
    axes[2].set_ylabel("output spikes", fontsize=14)
    for ax in axes:
        ax.tick_params(labelsize=12)
    save(fig, path, title)


def plot_density(path, title, recordings):
    maps = ["input", "conv1", "conv2", "conv3"]
    fig, axes = plt.subplots(len(recordings), len(maps), squeeze=False,
                             figsize=(5.5 * len(maps), 5.2 * len(recordings)))
    for row, (label, layers) in zip(axes, recordings):
        for ax, p in zip(row, maps):
            _, ids, shape = layers[p]
            image = ax.imshow(pixel_counts(ids, shape), cmap="magma", vmin=0)
            fig.colorbar(image, ax=ax, fraction=0.046)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{p} ({shape[0]}x{shape[1]})", fontsize=14)
        row[0].set_ylabel(label, fontsize=13)
    save(fig, path, title)


def slug(name):
    return name.lower().replace(" ", "_")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", nargs="+", choices=list(CHECKPOINTS), default=["ptq"])
    parser.add_argument("--subjects", type=int, nargs="+", default=[21, 22, 23],
                        help="training subjects whose recordings are used")
    parser.add_argument("--test", action="store_true",
                        help="use the test set instead (only once it is cleared for this)")
    parser.add_argument("--examples", type=Path, default=None,
                        help="examples.csv of margins.py: also draw these recordings")
    parser.add_argument("--ours-neurons", type=Path, nargs="*", default=[],
                        help="per_neuron_rates.npz of our_rates.py: add our neurons to the histograms")
    parser.add_argument("--ours", type=Path, nargs="*", default=[],
                        help="our run folders to compare with (spikes.csv, last epoch)")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N recordings and examples (a quick check)")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "reference_rates")
    args = parser.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    dataset = DVSGesture(save_to=str(args.data.resolve()), train=not args.test)
    names = list(DVSGesture.classes)
    # the same order as split_train_validation in data.py: sorted by file, then by subject
    order = sorted(range(len(dataset)), key=lambda i: dataset.data[i])
    indices = order if args.test else [i for i in order if dataset.users[i] in args.subjects]
    split = "test set" if args.test else f"training subjects {', '.join(map(str, args.subjects))}"
    if args.limit is not None:
        indices = indices[:args.limit]
    print(f"{len(indices)} recordings of the {split}, device {device}")

    examples = []
    if args.examples is not None:
        if args.test:
            parser.error("--examples are validation recordings; not with --test")
        with open(args.examples) as f:
            for r in csv.DictReader(f):
                i = int(r["index"])
                if dataset.users[i] != int(r["subject"]) or names[dataset.targets[i]] != r["true"]:
                    raise SystemExit(f"Recording {i} is not subject {r['subject']}, {r['true']}")
                examples.append(r)
        examples = examples[:args.limit]

    ours = [read_ours(d.resolve()) for d in args.ours]
    ours_neurons = {}
    for path in args.ours_neurons:
        with np.load(path) as f:
            ours_neurons[str(f["label"])] = {layer: f[layer] for layer in SPIKING if layer in f}
    for label, subjects, _ in ours:
        if not args.test and subjects is not None and sorted(subjects) != sorted(args.subjects):
            print(f"Note: {label} was validated on subjects {subjects}, not {args.subjects}")

    networks = {w: {} for w in WINDOWS}
    per_neuron = {w: {} for w in WINDOWS}
    outputs = {}
    rows_out = []
    stat_rows = []
    for name in args.checkpoint:
        net = load_network(name, device)
        label = LABELS[name]
        counts = {w: {layer: [] for layer in ("input",) + SPIKING} for w in WINDOWS}
        seconds = {w: [] for w in WINDOWS}
        targets, users = [], []
        outputs[label] = []
        right = 0
        for start in range(0, len(indices), args.batch_size):
            batch = indices[start:start + args.batch_size]
            data = [reference_frames(dataset, i) for i in batch]
            results = run_batch(net, [f for f, _ in data], device)
            for i, (frames, target), (layers, _) in zip(batch, data, results):
                length = len(frames)
                for w, window in WINDOWS.items():
                    c = neuron_counts(layers, window)
                    for layer in counts[w]:
                        counts[w][layer].append(c[layer])
                    seconds[w].append(min(length, window or length) * BIN_MS / 1000.0)
                targets.append(int(target))
                users.append(int(dataset.users[i]))
                out_counts = np.bincount(layers["output"][1], minlength=NUM_CLASSES)
                ranked = np.argsort(out_counts, kind="stable")
                predicted = int(ranked[-1])
                right += predicted == target
                outputs[label].append((out_counts, target))
                rows_out.append(dict(
                    checkpoint=name, index=i, subject=dataset.users[i], true=names[target],
                    predicted=names[predicted], seconds=length * BIN_MS / 1000.0,
                    **{f"spikes_{layer}": len(layers[layer][1]) for layer in ("input",) + SPIKING},
                    **{f"output_{c}": int(out_counts[c]) for c in range(NUM_CLASSES)}))
            print(f"{label}: {min(start + args.batch_size, len(indices))}/{len(indices)}, "
                  f"{right} right so far", flush=True)
        for w in WINDOWS:
            networks[w][label] = {}
            per_neuron[w][label] = {}
            s = np.array(seconds[w])
            for layer in SPIKING:
                c = np.array(counts[w][layer])
                stats = activity_stats(c, s)
                networks[w][label][layer] = stats
                per_neuron[w][label][layer] = (c / s[:, None]).mean(axis=0)
                stat_rows.append(dict(checkpoint=name, window=w, layer=layer, recordings=len(s),
                                      **{k: round(float(v), 4) for k, v in stats.items()}))
            # for selectivity.py, the same layout as our_rates.py's per_recording_counts.npz
            np.savez(out / f"per_recording_counts_{name}_{w}.npz",
                     label=f"{label}, {WINDOW_TITLES[w]}",
                     note=split if args.test else f"{split}, training data of this network",
                     classes=np.array(names), labels=np.array(targets),
                     subjects=np.array(users), seconds=s,
                     layers=np.array(("input",) + SPIKING),
                     **{f"counts_{l}": np.array(counts[w][l]) for l in ("input",) + SPIKING},
                     **{f"shape_{l}": np.array(SHAPES[l]) for l in ("input",) + SPIKING})
            events = np.array([x.sum() for x in counts[w]["input"]]) / s
            print(f"{label}, {WINDOW_TITLES[w]}: input {events.mean():.0f} events/s; "
                  + ", ".join(f"{layer} {networks[w][label][layer]['mean_hz']:.1f} Hz"
                              for layer in SPIKING))
        print(f"{label}: {right}/{len(indices)} right ({100 * right / len(indices):.1f}%)"
              + ("" if args.test else ", but these recordings were in its training set"))

        # the example recordings, drawn as rasters.py draws ours
        density = {}
        for start in range(0, len(examples), args.batch_size):
            chunk = examples[start:start + args.batch_size]
            data = [reference_frames(dataset, int(r["index"])) for r in chunk]
            results = run_batch(net, [f for f, _ in data], device)
            for k, (r, (frames, target), (layers, voltage)) in enumerate(zip(chunk, data, results)):
                n = start + k
                out_counts = np.bincount(layers["output"][1], minlength=NUM_CLASSES)
                ranked = np.argsort(out_counts, kind="stable")
                predicted, second = int(ranked[-1]), int(ranked[-2])
                end = len(frames) * BIN_MS / 1000.0
                title = (f"{label}: {r['true']}, subject {r['subject']}, called {names[predicted]} "
                         f"({out_counts[predicted]} spikes; second {names[second]}, "
                         f"{out_counts[second]}). Ours ({r['kind'].replace('_', ' ')}): called "
                         f"{r['predicted']}, margin {r['margin']}")
                folder = out / name / f"{n:02d}_{r['kind']}_{slug(r['true'])}_s{r['subject']}"
                folder.mkdir(parents=True, exist_ok=True)
                plot_rasters(folder / "rasters.png", title, layers, end)
                plot_rasters(folder / "rasters_sorted.png",
                             f"{title}\nrows sorted by spike count in the recording", layers, end,
                             sort=True)
                plot_rates(folder / "spike_rate.png", title, layers, end)
                plot_counts(folder / "spike_counts.png", title, layers)
                plot_output(folder / "output.png", title, layers, voltage, names.index(r["true"]),
                            predicted, second, names)
                density.setdefault(r["true"], []).append(
                    (f"{n:02d}, subject {r['subject']}\ncalled {names[predicted]}", layers))
        for true, recordings in density.items():
            plot_density(out / name / f"density_maps_{slug(true)}.png",
                         f"{label}, {true}: spikes per pixel, summed over channels and the whole "
                         "recording; each panel has its own scale", recordings)

    for w in WINDOWS:
        for label, rates in ours_neurons.items():
            per_neuron[w][label] = rates
        for label, rates in per_neuron[w].items():
            if label in LABELS.values():
                name = next(k for k, v in LABELS.items() if v == label)
                np.savez(out / f"per_neuron_rates_{name}_{w}.npz", **rates)
        compared = dict(networks[w])
        for label, _, stats in ours:
            compared[label] = stats
        plot_rates_by_layer(out / f"rates_by_layer_{w}.png",
                            f"Spikes per neuron per second, {split}, reference: "
                            f"{WINDOW_TITLES[w]}; ours: validation, 4 s trial", compared)
        plot_rate_histograms(out / f"rate_histograms_{w}.png",
                             f"Per-neuron rates, {split}, {WINDOW_TITLES[w]}", per_neuron[w])
    plot_output_counts(out / "output_counts.png",
                       f"Output spikes per recording, {split}"
                       + ("" if args.test else " (training data for the reference network)"),
                       outputs)
    for path, rows in ((out / "activity.csv", stat_rows), (out / "per_recording.csv", rows_out)):
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Figures and tables in {out}")


if __name__ == "__main__":
    main()
