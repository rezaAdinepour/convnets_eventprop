"""Our network's counterpart of reference_rates.py: per-neuron spike rates and the readout.

    python our_rates.py RUN_DIR [--epoch N] [--out DIR]

Runs the run's network (weights of the last epoch, or --epoch) on its validation recordings,
without augmentation, and records the spike count of every neuron of every spiking layer.
Files in --out (default: Experiments/our_rates_<run>):
  per_neuron_rates.npz   spikes per neuron per second of each layer (mean over recordings),
                         for reference_rates.py --ours-neurons
  per_recording_counts.npz  spikes of every neuron (input included) in every recording, with the
                         gestures and subjects, for selectivity.py
  activity.csv           mean, sd and percentiles across neurons, silent neurons (as there)
  rate_histograms.png    distribution of the per-neuron rates of each layer
  output_readout.png     probability of the true class against the best other class, and the
                         margin (first - second probability), as output_counts.png there
The activity of the last epoch is also in the run's spikes.csv; both are printed to compare.
"""
import argparse
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ml_genn.callbacks import SpikeRecorder
from ml_genn.utils.data import calc_max_spikes
from tonic.datasets import DVSGesture

from data import (CACHE_DIR, COUNT_LEVELS, DATA_DIR, EVDOWNSAMPLING_PARAMS, RESULTS_DIR,
                  encode_recordings, input_channels, load_dataset, split_train_validation)
from ensemble import load_run_config, mean_weights, softmax
from model import (BATCH_SIZE, HIDDEN_SIZE, MAX_DELAY_MS, TAU_MEM_MS, TAU_SYN_MS, build_network,
                   compile_for_inference)
from plots import train_dir

COLOUR = "tab:purple"


def activity_stats(counts, seconds):
    rates = counts / seconds
    per_neuron = rates.mean(axis=0)
    p5, p50, p95 = np.percentile(per_neuron, (5, 50, 95))
    return dict(mean_hz=per_neuron.mean(), sd_hz=per_neuron.std(), p5_hz=p5, p50_hz=p50,
                p95_hz=p95, silent_fraction=np.mean(counts.sum(axis=0) == 0),
                max_spikes_in_recording=int(counts.max()),
                mean_spikes_per_neuron=counts.mean())


def logged_activity(run_dir, epoch):
    with open(run_dir / "spikes.csv") as f:
        return {r["layer"]: float(r["mean_per_neuron"]) for r in csv.DictReader(f)
                if r["split"] == "validation" and int(r["epoch"]) == epoch}


def save(fig, path, title):
    fig.suptitle(title, fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--epoch", type=int, default=None, help="default: the last")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    run_dir = train_dir(args.run_dir.resolve())
    config = load_run_config(run_dir, test=False)
    epoch = config["epochs"] - 1 if args.epoch is None else args.epoch
    name = run_dir.parent.name if run_dir.name == "train" else run_dir.name
    label = name.split("_", 4)[-1]
    out = (args.out or RESULTS_DIR / f"our_rates_{label}").resolve()
    out.mkdir(parents=True, exist_ok=True)

    # runs from Artemis name its cache folder; then the local one (the cache key does not
    # depend on the folder)
    cache_dir = config.get("cache_dir")
    if cache_dir is not None and not Path(cache_dir).is_dir():
        print(f"Cache {cache_dir} not here, using {CACHE_DIR}")
        cache_dir = CACHE_DIR

    dataset = load_dataset(args.data.resolve(), train=True)
    _, indices = split_train_validation(dataset, config["val_subjects"])
    x, y, _ = encode_recordings(dataset, indices, config["encoding"],
                                trial_ms=config.get("trial_ms"), cache_dir=cache_dir,
                                crop_ms=config.get("crop_ms"),
                                evd_params=config.get("evd_params", EVDOWNSAMPLING_PARAMS),
                                count_levels=config.get("count_levels", COUNT_LEVELS))
    trial_s = config["example_timesteps"] / 1000.0
    subjects = sorted({dataset.users[i] for i in indices})

    # as ensemble.py builds it
    network = build_network(BATCH_SIZE * calc_max_spikes(x), (), MAX_DELAY_MS,
                            downsample=config.get("downsample", "pool"),
                            hidden=config.get("hidden", True),
                            tau_mem_ms=config.get("tau_mem_ms", TAU_MEM_MS),
                            tau_syn_ms=config.get("tau_syn_ms", TAU_SYN_MS),
                            tau_syn_conv_ms=config.get("tau_syn_conv_ms"),
                            channels=config["channels"], synapse=config["synapse"],
                            subtract_reset=config["subtract_reset"], readout=config["readout"],
                            readout_start_ms=config.get("readout_start_ms"),
                            input_channels=input_channels(
                                config["encoding"], config.get("count_levels", COUNT_LEVELS)),
                            recurrent_weight_sd=config["recurrent_weight_sd"],
                            adapt_beta=config.get("adapt_beta", 0.0),
                            adapt_tau_ms=config.get("adapt_tau_ms", 500.0),
                            hidden_size=config.get("hidden_size", HIDDEN_SIZE))
    input_pop, output_pop = network.populations[0], network.populations[-1]
    spiking = network.populations[1:-1]
    weights = mean_weights(run_dir, [c.name for c in network.connections], [epoch])
    for c in network.connections:
        c.connectivity.weight = weights[c.name]
    for pop in network.populations:
        tau = run_dir / "checkpoints" / f"{epoch}-{pop.name}-tau_mem.npy"
        if tau.exists():
            pop.neuron.tau_mem = np.load(tau)
    os.chdir(out)
    callbacks = [SpikeRecorder(p, key=p.name, record_counts=True, example_filter=np.arange(len(x)))
                 for p in spiking]
    compiled = compile_for_inference(network, config["example_timesteps"])
    with compiled:
        readout, recorded = compiled.predict({input_pop: x}, output_pop, callbacks=callbacks)
    readout = readout[output_pop]
    right = readout.argmax(axis=1) == y
    print(f"{name}, epoch {epoch}: {right.sum()}/{len(y)} right "
          f"({100 * right.mean():.1f}%), subjects {subjects}")

    logged = logged_activity(run_dir, epoch)
    rates, rows = {}, []
    for p in spiking:
        counts = np.asarray(recorded[p.name], dtype=float)  # (recordings, neurons)
        stats = activity_stats(counts, trial_s)
        rates[p.name] = (counts / trial_s).mean(axis=0)
        rows.append(dict(window="trial", layer=p.name, recordings=len(counts),
                         **{k: round(float(v), 4) for k, v in stats.items()}))
        print(f"{p.name}: {stats['mean_hz']:.2f} Hz (median {stats['p50_hz']:.2f}, sd "
              f"{stats['sd_hz']:.2f}, {100 * stats['silent_fraction']:.1f}% silent); "
              f"spikes.csv: {logged.get(p.name, float('nan')) / trial_s:.2f} Hz")
    np.savez(out / "per_neuron_rates.npz", label=f"ours, {label} (epoch {epoch})",
             subjects=np.array(subjects), **rates)
    # the same layout as reference_rates.py's per_recording_counts_*.npz; neuron ids in (H, W, C)
    counts = {"counts_input": np.array([np.diff(s.end_spikes, prepend=0) for s in x]),
              "shape_input": np.atleast_1d(input_pop.shape)}
    for p in spiking:
        counts[f"counts_{p.name}"] = np.asarray(recorded[p.name], dtype=np.int64)
        counts[f"shape_{p.name}"] = np.atleast_1d(p.shape)
    np.savez(out / "per_recording_counts.npz", label=f"ours, {label} (epoch {epoch})",
             note="validation recordings", classes=np.array(DVSGesture.classes),
             labels=np.asarray(y), subjects=np.array([dataset.users[i] for i in indices]),
             seconds=np.full(len(y), trial_s), layers=np.array(["input"] + [p.name for p in spiking]),
             **counts)
    with open(out / "activity.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    title = f"Ours ({label}, epoch {epoch}), validation subjects {', '.join(map(str, subjects))}"
    fig, axes = plt.subplots(len(spiking), 1, figsize=(14, 3.8 * len(spiking)))
    for ax, p in zip(axes, spiking):
        ax.hist(rates[p.name], bins=60, color=COLOUR, alpha=0.6)
        ax.set_title(f"{p.name}: mean {rates[p.name].mean():.1f} Hz", fontsize=15, loc="left")
        ax.set_ylabel("neurons", fontsize=13)
        ax.set_xlim(left=0)
        ax.tick_params(labelsize=12)
    axes[-1].set_xlabel("spikes per neuron per second (mean over recordings)", fontsize=13)
    save(fig, out / "rate_histograms.png", f"Per-neuron rates, {title}")

    probabilities = softmax(readout)
    ranked = np.sort(probabilities, axis=1)
    true = probabilities[np.arange(len(y)), y]
    other = np.where(np.eye(probabilities.shape[1], dtype=bool)[y], -1, probabilities).max(axis=1)
    margin = ranked[:, -1] - ranked[:, -2]
    fig, (ax_p, ax_m) = plt.subplots(1, 2, figsize=(18, 6.5))
    edges = np.linspace(0, 1, 26)
    ax_p.hist(true, bins=edges, color="tab:blue", alpha=0.55, label="true class")
    ax_p.hist(other, bins=edges, color="tab:red", alpha=0.55, label="best other class")
    ax_p.set_xlabel("softmax probability of the readout", fontsize=13)
    ax_p.set_title(f"{100 * right.mean():.1f}% right ({len(y)} recordings)", fontsize=15,
                   loc="left")
    ax_m.hist(margin[right], bins=edges, color="tab:blue", alpha=0.55, label="right")
    ax_m.hist(margin[~right], bins=edges, color="tab:red", alpha=0.75, label="wrong")
    ax_m.set_xlabel("margin: first - second probability", fontsize=13)
    for ax in (ax_p, ax_m):
        ax.set_ylabel("recordings", fontsize=13)
        ax.legend(fontsize=12, frameon=False)
        ax.tick_params(labelsize=12)
    save(fig, out / "output_readout.png", f"Readout per recording, {title}")
    print(f"Figures and tables in {out}")


if __name__ == "__main__":
    main()
