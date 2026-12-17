"""What every layer does for single recordings: spike rasters, output traces, density maps.

    python rasters.py results/margins/examples.csv WORK_DIR_NAME=RUN_DIR [...]

examples.csv comes from margins.py. Its folder column names the WORK_DIR of ensemble.py the
recording was scored in; say for each of them which run that was. Validation recordings only.

Files in --out, one folder NN_<kind>_<class>_sSS per recording with:
  rasters.png       input and every spiking layer (rows grouped by channel)
  rasters_sorted.png  the same with the rows sorted by spike count in the recording, busiest
                    first; below the dashed line the neurons silent in this recording
  spike_rate.png    mean rate of each layer over time
  spike_counts.png  spikes per channel (hidden: per neuron, sorted)
  output.png        output voltages, the class probabilities if the readout stopped at that
                    time, and the final probabilities
and for all of them:
  density_maps_<class>.png   spikes per pixel of input, conv1, conv2, conv3 (before pooling)
  summary.txt                spikes per layer, probability of the true class over time, and
                             when the final answer takes the lead for good

--show N [N ...] also opens the rasters of examples N (the NN of the folder names; --show alone:
all of them) in interactive windows, to zoom and pan with the toolbar, after all files are saved.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ml_genn.callbacks import SpikeRecorder, VarRecorder
from ml_genn.utils.data import calc_max_spikes
from tonic.datasets import DVSGesture

from data import (BIN_MS, DATA_DIR, EVDOWNSAMPLING_PARAMS, INPUT_SHAPE, NUM_CLASSES, RESULTS_DIR,
                  encode_recordings, load_dataset, split_train_validation)
from ensemble import load_run_config, mean_weights, softmax
from model import BATCH_SIZE, build_network, compile_for_inference
from plots import train_dir

if "--show" in sys.argv:
    # plots.py sets Agg on import; --show needs an interactive backend (checked in main)
    try:
        plt.switch_backend("QtAgg")
    except ImportError:
        pass

SPIKING = ("conv1", "conv2", "conv3", "hidden")
SPIKE_COLOUR = "darkorange"
RATE_BIN_MS = 20
# run_config keys that are also arguments of build_network
NETWORK_KEYS = ("downsample", "hidden", "tau_mem_ms", "tau_syn_ms", "channels", "synapse",
                "subtract_reset", "readout", "readout_start_ms", "recurrent_weight_sd",
                "adapt_beta", "adapt_tau_ms", "hidden_size", "tau_syn_conv_ms")


def input_spikes(spikes):
    counts = np.diff(spikes.end_spikes, prepend=0)
    return spikes.spike_times, np.repeat(np.arange(len(counts)), counts)


def slug(name):
    return name.lower().replace(" ", "_")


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


def running_probabilities(voltage, trial_ms):
    """Class probabilities if the AvgVarExpWeight readout stopped at each time step."""
    t = np.arange(len(voltage)) * BIN_MS
    weight = np.exp(-t / trial_ms) * BIN_MS / trial_ms
    readout = np.cumsum(weight[:, None] * voltage, axis=0)
    return readout, softmax(readout)


def save(fig, path, title, keep_open=False):
    fig.suptitle(title, fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=130)
    if keep_open:
        fig.canvas.manager.set_window_title(f"{path.parent.name}/{path.name}")
    else:
        plt.close(fig)


def layer_axes(layers, height, sharex=True):
    return plt.subplots(len(layers), 1, figsize=(22, height * len(layers)), sharex=sharex)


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


def plot_rasters(path, title, layers, end, keep_open=False, sort=False):
    """sort: rows by spike count in the recording, busiest first (dashed line: silent below)."""
    height = 6.0
    fig, axes = layer_axes(layers, height)
    for ax, (name, (times, ids, shape)) in zip(axes, layers.items()):
        neurons = int(np.prod(shape))
        # as tall as one row, but at least one pixel
        size = max(0.85 * height * 72 / neurons, 0.55)
        rows = by_count(ids, neurons)[0] if sort else by_channel(ids, shape)
        ax.plot(times / 1000.0, rows, ls="", marker="|", markersize=size,
                markeredgewidth=0.55, color=SPIKE_COLOUR)
        ax.set_ylim(neurons, 0)
        ax.set_xlim(0, end)
        heading = f"{name}: {len(ids)} spikes, {len(ids) / neurons:.1f} per neuron"
        if sort:
            active, shared = count_summary(by_count(ids, neurons)[1])
            if active < neurons:
                ax.axhline(active, color="grey", ls="--", lw=1)
            ax.set_ylabel("neuron, busiest first", fontsize=14)
            heading += f"; {shared}"
        elif len(shape) == 3:
            block = shape[0] * shape[1]
            step = max(shape[2] // 12, 1)
            ax.set_yticks((np.arange(0, shape[2], step) + 0.5) * block,
                          range(0, shape[2], step))
            ax.set_ylabel("channel", fontsize=14)
        else:
            ax.set_ylabel("neuron", fontsize=14)
        ax.set_title(heading, fontsize=15, loc="left")
        ax.tick_params(labelsize=12, labelbottom=True)
    axes[-1].set_xlabel("time (s)", fontsize=14)
    save(fig, path, title, keep_open)


def plot_rates(path, title, layers, end):
    fig, axes = layer_axes(layers, 3.6)
    edges = np.arange(0.0, end + RATE_BIN_MS / 2000.0, RATE_BIN_MS / 1000.0)
    for ax, (name, (times, ids, shape)) in zip(axes, layers.items()):
        counts, _ = np.histogram(times / 1000.0, edges)
        rate = counts / np.prod(shape) / (RATE_BIN_MS / 1000.0)
        ax.plot((edges[:-1] + edges[1:]) / 2, rate, color=SPIKE_COLOUR, lw=1.8)
        ax.set_xlim(0, end)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.set_ylabel("Hz per neuron", fontsize=14)
        ax.set_title(f"{name}: mean {len(ids) / np.prod(shape) / end:.1f} Hz", fontsize=15,
                     loc="left")
        ax.tick_params(labelsize=12, labelbottom=True)
    axes[-1].set_xlabel("time (s)", fontsize=14)
    save(fig, path, title)


def plot_counts(path, title, layers):
    """Spikes of every channel; for the dense layer of every neuron, busiest first."""
    fig, axes = layer_axes(layers, 3.6, sharex=False)
    for ax, (name, (_, ids, shape)) in zip(axes, layers.items()):
        if len(shape) == 3:
            counts, label = np.bincount(ids % shape[2], minlength=shape[2]), "channel"
            ax.set_xticks(range(shape[2]), ("OFF", "ON") if name == "input" else None)
        else:
            counts = np.sort(np.bincount(ids, minlength=shape[0]))[::-1]
            label = "neuron, sorted by spike count"
        ax.bar(np.arange(len(counts)), counts, color=SPIKE_COLOUR,
               width=0.8 if len(shape) == 3 else 1.0)
        ax.margins(x=0.01)
        ax.set_xlabel(label, fontsize=13)
        ax.set_ylabel("spikes", fontsize=14)
        ax.set_title(name, fontsize=15, loc="left")
        ax.tick_params(labelsize=12)
    save(fig, path, title)


def plot_output(path, title, voltage, probabilities, true, predicted, second, names):
    # the classes that matter in colour, the rest grey
    colours = {second: "tab:green", predicted: "tab:red", true: "tab:blue"}
    order = [c for c in range(NUM_CLASSES) if c not in colours] + list(colours)
    role = {second: "second", predicted: "called", true: "true"}
    if predicted == true:
        role[true] = "true, called"
    elif second == true:
        role[true] = "true, second"
    t = np.arange(len(voltage)) * BIN_MS / 1000.0
    fig, axes = plt.subplots(3, 1, figsize=(22, 22), height_ratios=(3, 3, 2))
    for ax, values, label in ((axes[0], voltage, "output voltage"),
                              (axes[1], probabilities, "probability if stopped here")):
        for c in order:
            ax.plot(t, values[:, c], color=colours.get(c, "lightgrey"),
                    lw=1.8 if c in colours else 1.0,
                    label=f"{names[c]} ({role[c]})" if c in colours else None)
        ax.set_xlim(0, t[-1])
        ax.grid(alpha=0.3)
        ax.set_xlabel("time (s)", fontsize=14)
        ax.set_ylabel(label, fontsize=14)
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.1), ncols=3, fontsize=14, frameon=False)
    axes[1].set_ylim(0, 1)
    axes[2].bar(range(NUM_CLASSES), probabilities[-1],
                color=[colours.get(c, "lightgrey") for c in range(NUM_CLASSES)])
    axes[2].set_xticks(range(NUM_CLASSES), names, rotation=20)
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("final probability", fontsize=14)
    for ax in axes:
        ax.tick_params(labelsize=12)
    save(fig, path, title)


def plot_density(path, title, recordings):
    """One row per recording: spikes per pixel of the input and the conv layers."""
    maps = [p for p in recordings[0][1] if len(recordings[0][1][p][2]) == 3]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("examples", type=Path, help="examples.csv of margins.py")
    parser.add_argument("runs", nargs="+", metavar="WORK_DIR_NAME=RUN_DIR")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "rasters")
    parser.add_argument("--show", type=int, nargs="*", default=None, metavar="N",
                        help="open the rasters of these examples (none given: all) in windows")
    args = parser.parse_args()
    if not all("=" in r for r in args.runs):
        parser.error("give every run as WORK_DIR_NAME=RUN_DIR")
    run_dirs = {name: train_dir(d) for name, d in (r.split("=", 1) for r in args.runs)}
    with open(args.examples) as f:
        rows = list(csv.DictReader(f))
    if args.show is not None:
        shown = set(args.show) if args.show else set(range(len(rows)))
        if shown - set(range(len(rows))):
            parser.error(f"--show: the examples are numbered 0 to {len(rows) - 1}")
        if matplotlib.get_backend().lower() == "agg":
            parser.error("--show needs an interactive matplotlib backend (e.g. pip install PyQt6 "
                         "in this environment) and a display")
    else:
        shown = set()
    missing = sorted({r["folder"] for r in rows} - set(run_dirs))
    if missing:
        parser.error(f"no run given for {', '.join(missing)}")
    names = list(DVSGesture.classes)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # one network for all runs (a second build renames the layers), so they must agree
    configs = {name: load_run_config(d, test=False) for name, d in run_dirs.items()}
    config = next(iter(configs.values()))
    compared = NETWORK_KEYS + ("encoding", "crop_ms", "trial_ms", "example_timesteps")
    for name, c in configs.items():
        different = [k for k in compared if c.get(k) != config.get(k)]
        if different:
            raise SystemExit(f"The runs differ in {different}")
        if {r["run"] for r in rows if r["folder"] == name} - {f"seed{c['seed']}"}:
            raise SystemExit(f"{name}: the examples are not from seed {c['seed']}")
    if config["encoding"] != "evdownsampling" or not config["hidden"] or config.get("tau_layers"):
        raise SystemExit("Only for evdownsampling input, a hidden layer and fixed time constants")
    if config["readout"] != "avg_var_exp_weight" or config.get("readout_start_ms") is not None:
        raise SystemExit("Only for the AvgVarExpWeight readout over the whole trial")

    dataset = load_dataset(args.data.resolve(), train=True)
    inputs = {}
    for name, c in configs.items():
        _, indices = split_train_validation(dataset, c["val_subjects"])
        x, y, _ = encode_recordings(dataset, indices, c["encoding"], trial_ms=c.get("trial_ms"),
                                    cache_dir=c.get("cache_dir"), crop_ms=c.get("crop_ms"),
                                    evd_params=c.get("evd_params", EVDOWNSAMPLING_PARAMS))
        chosen = [r for r in rows if r["folder"] == name]
        for r in chosen:
            i = int(r["position"])
            if names[y[i]] != r["true"] or dataset.users[indices[i]] != int(r["subject"]):
                raise SystemExit(f"{name}, position {i} is not the recording in {args.examples}")
        inputs[name] = [x[int(r["position"])] for r in chosen]

    timesteps = config["example_timesteps"]
    most = max(calc_max_spikes(x) for x in inputs.values() if x)
    network = build_network(BATCH_SIZE * most, **{k: config[k] for k in NETWORK_KEYS
                                                  if k in config})
    populations = {p.name: p for p in network.populations}
    input_pop, output_pop = network.populations[0], network.populations[-1]
    os.chdir(out)

    results = {}
    for name, d in run_dirs.items():
        x = inputs[name]
        if not x:
            continue
        last = configs[name]["epochs"] - 1
        weights = mean_weights(d, [c.name for c in network.connections], [last])
        for c in network.connections:
            c.connectivity.weight = weights[c.name]
        # the filter skips the padding of the batch
        keep = np.arange(len(x))
        callbacks = [SpikeRecorder(populations[p], key=p, example_filter=keep) for p in SPIKING]
        callbacks.append(VarRecorder(output_pop, "v", key="voltage", example_filter=keep))
        compiled = compile_for_inference(network, timesteps)
        with compiled:
            readout, recorded = compiled.predict({input_pop: x}, output_pop, callbacks=callbacks)
        chosen = [n for n, r in enumerate(rows) if r["folder"] == name]
        for k, n in enumerate(chosen):
            layers = {"input": (*input_spikes(x[k]), INPUT_SHAPE)}
            for p in SPIKING:
                times, ids = recorded[p]
                layers[p] = (times[k], ids[k], tuple(np.atleast_1d(populations[p].shape)))
            results[n] = (layers, recorded["voltage"][k], readout[output_pop][k])
        print(f"{name}: {len(x)} recordings from {d.name}")

    density = {}
    lines = [f"{'#':>2} {'kind':<16} {'true':<14} {'called':<16} {'margin':>6}  "
             + " ".join(f"{p:>7}" for p in ("input",) + SPIKING)
             + "  hidden silent  p(true) at 1/2/3/4 s      leads from"]
    for n, r in enumerate(rows):
        layers, voltage, readout = results[n]
        running, probabilities = running_probabilities(voltage, timesteps * BIN_MS)
        if np.abs(running[-1] - readout).max() > 0.01 * max(np.abs(readout).max(), 1e-6):
            print(f"Warning: example {n}: the traces do not add up to the network's readout")
        order = np.argsort(softmax(readout[None])[0])
        predicted, second, true = order[-1], order[-2], names.index(r["true"])
        final = softmax(readout[None])[0]
        margin = final[predicted] - final[second]
        if names[predicted] != r["predicted"] or abs(margin - float(r["margin"])) > 0.01:
            print(f"Warning: example {n} now gives {names[predicted]} ({margin:.3f}), examples.csv "
                  f"has {r['predicted']} ({r['margin']})")
        # last time step at which another class was ahead
        behind = np.flatnonzero(probabilities.argmax(axis=1) != predicted)
        lead = (behind[-1] + 1) * BIN_MS / 1000.0 if len(behind) else 0.0
        at = [min(s * 1000 // BIN_MS, len(probabilities)) - 1 for s in (1, 2, 3, 4)]
        title = (f"{r['kind'].replace('_', ' ')}: {r['true']}, subject {r['subject']}, called "
                 f"{names[predicted]} (second {names[second]}, margin {margin:.2f})")
        folder = out / f"{n:02d}_{r['kind']}_{slug(r['true'])}_s{r['subject']}"
        folder.mkdir(exist_ok=True)
        end = timesteps * BIN_MS / 1000.0
        plot_rasters(folder / "rasters.png", title, layers, end, keep_open=n in shown)
        plot_rasters(folder / "rasters_sorted.png",
                     f"{title}\nrows sorted by spike count in the recording", layers, end,
                     keep_open=n in shown, sort=True)
        plot_rates(folder / "spike_rate.png", title, layers, end)
        plot_counts(folder / "spike_counts.png", title, layers)
        plot_output(folder / "output.png", title, voltage, probabilities, true, predicted, second,
                    names)
        label = f"{n:02d}, subject {r['subject']}\ncalled {names[predicted]}, margin {margin:.2f}"
        density.setdefault(r["true"], []).append((label, layers))
        hidden = np.bincount(layers["hidden"][1], minlength=layers["hidden"][2][0])
        lines.append(f"{n:2d} {r['kind']:<16} {r['true']:<14} {names[predicted]:<16} {margin:6.2f}  "
                     + " ".join(f"{len(layers[p][1]):7d}" for p in ("input",) + SPIKING)
                     + f"  {100 * (hidden == 0).mean():12.1f}%  "
                     + " ".join(f"{probabilities[i, true]:5.2f}" for i in at)
                     + f"  {lead:10.2f} s")
    for true, recordings in density.items():
        plot_density(out / f"density_maps_{slug(true)}.png",
                     f"{true}: spikes per pixel, summed over "
                     "channels; each panel has its own scale", recordings)
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"Figures in {out}")
    if shown:
        print(f"Showing the rasters of examples {sorted(shown)}; close the windows to finish")
        plt.show()


if __name__ == "__main__":
    main()
