"""What every layer does for single recordings: spike rasters, output traces, density maps.

    python rasters.py results/margins/examples.csv WORK_DIR_NAME=RUN_DIR [...]

examples.csv comes from margins.py. Its folder column names the WORK_DIR of ensemble.py the
recording was scored in; say for each of them which run that was. Validation recordings only.

Files in --out:
  NN_<kind>_<class>_sSS.png  one recording: input and every spiking layer (rows grouped by
                             channel), output voltages, and the class probabilities if the
                             readout stopped at that time; histograms on the right
  density_maps.png           spikes per pixel of input, conv1, conv2, conv3 (before pooling)
  summary.txt                spikes per layer, probability of the true class over time, and
                             when the final answer takes the lead for good
"""
import argparse
import csv
import os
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

SPIKING = ("conv1", "conv2", "conv3", "hidden")
# run_config keys that are also arguments of build_network
NETWORK_KEYS = ("downsample", "hidden", "tau_mem_ms", "tau_syn_ms", "channels", "synapse",
                "subtract_reset", "readout", "readout_start_ms", "recurrent_weight_sd",
                "adapt_beta", "adapt_tau_ms", "hidden_size")


def input_spikes(spikes):
    counts = np.diff(spikes.end_spikes, prepend=0)
    return spikes.spike_times, np.repeat(np.arange(len(counts)), counts)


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


def plot_recording(path, title, layers, voltage, probabilities, true, predicted, second, names):
    rows = list(layers)
    heights = [1.2, 2, 2, 1.5, 2, 1.6, 1.6]
    fig, axes = plt.subplots(len(rows) + 2, 2, figsize=(13, 17),
                             gridspec_kw=dict(width_ratios=(6, 1), height_ratios=heights))
    end = len(voltage) * BIN_MS / 1000.0
    for (ax, side), name in zip(axes, rows):
        times, ids, shape = layers[name]
        neurons = int(np.prod(shape))
        ax.plot(times / 1000.0, by_channel(ids, shape), ",", color="black", alpha=0.4)
        ax.set_ylim(neurons, 0)
        ax.set_xlim(0, end)
        ax.set_ylabel(name)
        ax.set_title(f"{len(ids)} spikes, {len(ids) / neurons:.1f} per neuron", fontsize=8,
                     loc="left")
        if len(shape) == 3:
            channels = shape[2]
            side.barh(np.arange(channels), np.bincount(ids % channels, minlength=channels),
                      color="tab:grey")
            side.set_ylim(channels - 0.5, -0.5)
            side.set_ylabel("channel", fontsize=8)
        else:
            side.barh(np.arange(neurons), np.bincount(ids, minlength=neurons), height=1.0,
                      color="tab:grey")
            side.set_ylim(neurons, 0)
            side.set_ylabel("neuron", fontsize=8)
        side.set_xlabel("spikes", fontsize=8)
        side.tick_params(labelsize=7)

    # the classes that matter in colour, the rest grey
    colours = {second: "tab:orange", predicted: "tab:red", true: "tab:blue"}
    order = [c for c in range(NUM_CLASSES) if c not in colours] + list(colours)
    t = np.arange(len(voltage)) * BIN_MS / 1000.0
    for (ax, side), values, label in ((axes[-2], voltage, "output V"),
                                      (axes[-1], probabilities, "probability so far")):
        for c in order:
            ax.plot(t, values[:, c], color=colours.get(c, "lightgrey"), lw=0.9,
                    label=names[c] if c in colours else None)
        ax.set_xlim(0, end)
        ax.set_ylabel(label)
    axes[-1, 0].set_ylim(0, 1)
    axes[-1, 0].set_xlabel("time (s)")
    axes[-2, 0].legend(loc="upper left", fontsize=8)
    side = axes[-2, 1]
    side.barh(np.arange(NUM_CLASSES), probabilities[-1],
              color=[colours.get(c, "lightgrey") for c in range(NUM_CLASSES)])
    side.set_yticks(range(NUM_CLASSES), names, fontsize=6)
    side.invert_yaxis()
    side.set_xlim(0, 1)
    side.set_xlabel("final probability", fontsize=8)
    axes[-1, 1].axis("off")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("examples", type=Path, help="examples.csv of margins.py")
    parser.add_argument("runs", nargs="+", metavar="WORK_DIR_NAME=RUN_DIR")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "rasters")
    args = parser.parse_args()
    if not all("=" in r for r in args.runs):
        parser.error("give every run as WORK_DIR_NAME=RUN_DIR")
    run_dirs = {name: train_dir(d) for name, d in (r.split("=", 1) for r in args.runs)}
    with open(args.examples) as f:
        rows = list(csv.DictReader(f))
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

    maps = ["input"] + [p for p in SPIKING if p.startswith("conv")]
    fig, axes = plt.subplots(len(rows), len(maps), figsize=(2.4 * len(maps), 2.3 * len(rows)),
                             squeeze=False)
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
        file_name = f"{n:02d}_{r['kind']}_{r['true'].lower().replace(' ', '_')}_s{r['subject']}.png"
        plot_recording(out / file_name, title, layers, voltage, probabilities, true, predicted,
                       second, names)
        for col, p in enumerate(maps):
            _, ids, shape = layers[p]
            image = pixel_counts(ids, shape)
            ax = axes[n, col]
            ax.imshow(image, cmap="magma", vmin=0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{p if n == 0 else ''} max {image.max()}", fontsize=8)
        axes[n, 0].set_ylabel(f"{n:02d} {r['true']}\ncalled {names[predicted]}\n{margin:.2f}",
                              fontsize=8)
        hidden = np.bincount(layers["hidden"][1], minlength=layers["hidden"][2][0])
        lines.append(f"{n:2d} {r['kind']:<16} {r['true']:<14} {names[predicted]:<16} {margin:6.2f}  "
                     + " ".join(f"{len(layers[p][1]):7d}" for p in ("input",) + SPIKING)
                     + f"  {100 * (hidden == 0).mean():12.1f}%  "
                     + " ".join(f"{probabilities[i, true]:5.2f}" for i in at)
                     + f"  {lead:10.2f} s")
    fig.suptitle("Spikes per pixel, summed over channels; each panel has its own scale", y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 0.995))
    fig.savefig(out / "density_maps.png", dpi=110)
    plt.close(fig)
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"Figures in {out}")


if __name__ == "__main__":
    main()
