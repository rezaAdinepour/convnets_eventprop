"""Validation (or test) accuracy of single runs, their weight averages (SWA) and seed ensembles.

    python ensemble.py WORK_DIR RUN_DIR [RUN_DIR ...] [--train | --test [--split-runs]]

--best-train-epoch takes each run at its own epoch with the highest training accuracy in
metrics.csv (the final runs have no validation split), instead of one epoch for all;
--best-val-epoch at its epoch with the highest validation accuracy (runs with a validation
split, e.g. the cv8 folds on the test set with --split-runs). Runs of several folds go together
on the test set; columns are named by run when seeds repeat.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from ml_genn.utils.data import calc_max_spikes
from tonic.datasets import DVSGesture

from data import (COUNT_LEVELS, DATA_DIR, EVDOWNSAMPLING_PARAMS, MIRRORED_LABEL,
                  VALIDATION_SUBJECTS, encode_recordings, input_channels, jitter_spikes,
                  load_dataset, mirror_spikes, shuffle_blocks, split_train_validation)
from model import (BATCH_SIZE, CHANNELS, HIDDEN_SIZE, MAX_DELAY_MS, TAU_MEM_MS, TAU_SYN_MS,
                   build_network, compile_for_inference)
from plots import train_dir

# for older runs that did not save these
DEFAULTS = dict(channels=list(CHANNELS), readout="avg_var_exp_weight", synapse="exponential",
                subtract_reset=False, output_lr_factor=1.0, count_levels=COUNT_LEVELS,
                recurrent_weight_sd=0.0, val_subjects=list(VALIDATION_SUBJECTS))
PER_RUN = ("seed", "run", "config", "cache_dir")


def load_run_config(run_dir, test, split_runs=False):
    config = {**DEFAULTS, **json.loads((run_dir / "run_config.json").read_text())}
    # runs trained on the validation split only go on the test set as an analysis
    if bool(config.get("train_all")) != test and not (test and split_runs):
        raise SystemExit(f"{run_dir}: only final (train_all) runs go on the test set, "
                         "and only with --test")
    if config.get("delay_layers"):
        raise SystemExit(f"{run_dir} learns delays, which this script does not load")
    return config


def logged_validation(run_dir, epoch):
    with open(run_dir / "metrics.csv") as f:
        return next(int(row["val_correct"]) for row in csv.DictReader(f)
                    if int(row["epoch"]) == epoch)


def best_epoch(run_dir, split):
    """Epoch with the highest accuracy on split ("train": augmented, logged during training;
    "val": validation); the first one if several tie."""
    with open(run_dir / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda r: int(r[f"{split}_correct"]) / int(r[f"{split}_total"]))
    return int(best["epoch"])


def mean_weights(run_dir, connections, epochs):
    return {c: np.mean([np.load(run_dir / "checkpoints" / f"{e}-{c}-weight.npy")
                        for e in epochs], axis=0) for c in connections}


def softmax(readout):
    e = np.exp(readout - readout.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--epoch", type=int, help="default: last epoch")
    parser.add_argument("--best-train-epoch", action="store_true",
                        help="each run at its epoch with the highest training accuracy "
                             "(not with --epoch or SWA)")
    parser.add_argument("--best-val-epoch", action="store_true",
                        help="each run at its epoch with the highest validation accuracy "
                             "(not with --epoch or SWA)")
    parser.add_argument("--swa-epochs", type=int, default=20,
                        help="0: no SWA")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--train", action="store_true",
                        help="training recordings of the runs, without augmentation")
    parser.add_argument("--split-runs", action="store_true",
                        help="with --test: also runs trained on the validation split "
                             "(analysis only, never to choose anything)")
    parser.add_argument("--mirror", action="store_true",
                        help="validation only: swap left and right of the input, and the labels "
                             "of the left and right classes with it (for mirror_test.py)")
    parser.add_argument("--jitter-ms", type=int, default=0,
                        help="not with --test: blur the spike times by this sd "
                             "(for timing_test.py)")
    parser.add_argument("--shuffle-ms", type=int, default=0,
                        help="not with --test: put blocks of this length in random order")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    best_split = "train" if args.best_train_epoch else "val" if args.best_val_epoch else None
    if args.best_train_epoch and args.best_val_epoch:
        parser.error("give --best-train-epoch or --best-val-epoch, not both")
    if best_split and (args.epoch is not None or args.swa_epochs > 0):
        parser.error("--best-train-epoch and --best-val-epoch need --swa-epochs 0 and no --epoch")
    if args.split_runs and not args.test:
        parser.error("--split-runs needs --test")
    if args.train and args.test:
        parser.error("give --train or --test, not both")
    if args.mirror and args.test:
        parser.error("--mirror is only for validation")
    if args.test and (args.jitter_ms or args.shuffle_ms):
        parser.error("--jitter-ms and --shuffle-ms are not for the test set")
    if args.jitter_ms < 0 or args.shuffle_ms < 0 or (args.jitter_ms and args.shuffle_ms):
        parser.error("give one of --jitter-ms and --shuffle-ms, above 0")

    run_dirs = [train_dir(d) for d in args.run_dirs]
    configs = [load_run_config(d, args.test, args.split_runs) for d in run_dirs]
    # on the test set, runs of different folds may go together
    per_run = PER_RUN + (("val_subjects",) if args.test else ())
    shared = [{k: v for k, v in c.items() if k not in per_run} for c in configs]
    for d, s in zip(run_dirs[1:], shared[1:]):
        different = sorted(k for k in set(s) | set(shared[0]) if s.get(k) != shared[0].get(k))
        if different:
            raise SystemExit(f"{d} differs from {run_dirs[0]} in {different}")
    config = configs[0]
    epoch = config["epochs"] - 1 if args.epoch is None else args.epoch
    swa_epochs = range(epoch - args.swa_epochs + 1, epoch + 1)

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if (work_dir / "readouts.npz").exists():
        raise SystemExit(f"{work_dir / 'readouts.npz'} exists; choose a new work_dir")

    if args.test:
        dataset = load_dataset(args.data.resolve(), train=False)
        indices = list(range(len(dataset)))
    else:
        dataset = load_dataset(args.data.resolve(), train=True)
        train_indices, indices = split_train_validation(dataset, config["val_subjects"])
        if args.train:
            # same recordings as the training cache
            indices = train_indices
    x, y, _ = encode_recordings(dataset, indices, config["encoding"],
                                trial_ms=config.get("trial_ms"), cache_dir=config.get("cache_dir"),
                                crop_ms=config.get("crop_ms"),
                                evd_params=config.get("evd_params", EVDOWNSAMPLING_PARAMS),
                                count_levels=config.get("count_levels", COUNT_LEVELS))
    if args.mirror:
        x, y = [mirror_spikes(s) for s in x], MIRRORED_LABEL[y]
        print("Input mirrored, left and right labels swapped")
    if args.jitter_ms or args.shuffle_ms:
        trial_ms = config["crop_ms"]
        if not trial_ms or (args.shuffle_ms and trial_ms % args.shuffle_ms):
            raise SystemExit("This needs cropped recordings, and a whole number of blocks in them")
        rng = np.random.default_rng(0)
        change, size = ((jitter_spikes, args.jitter_ms) if args.jitter_ms
                        else (shuffle_blocks, args.shuffle_ms))
        x = [change(s, rng, size, trial_ms) for s in x]
        print(f"Input changed by {change.__name__}, {size} ms")
    subjects = np.array([dataset.users[i] for i in indices])

    # build once, a second build renames the layers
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
    connections = [c.name for c in network.connections]
    input_pop, output_pop = network.populations[0], network.populations[-1]
    os.chdir(work_dir)

    def predict(weights):
        for c in network.connections:
            c.connectivity.weight = weights[c.name]
        compiled = compile_for_inference(network, config["example_timesteps"])
        with compiled:
            readout, _ = compiled.predict({input_pop: x}, output_pop)
        return readout[output_pop]

    readouts = {}
    seeds = [c["seed"] for c in configs]
    for d, c in zip(run_dirs, configs):
        name = f"seed{c['seed']}" if len(set(seeds)) == len(seeds) else c.get("run", d.name)
        e = best_epoch(d, best_split) if best_split else epoch
        for pop in network.populations:
            tau = d / "checkpoints" / f"{e}-{pop.name}-tau_mem.npy"
            if tau.exists():
                pop.neuron.tau_mem = np.load(tau)
        readouts[name] = predict(mean_weights(d, connections, [e]))
        correct = (readouts[name].argmax(axis=1) == y).sum()
        logged = ("" if (args.test or args.train) and best_split != "val"
                  else f" (validation logged during training: {logged_validation(d, e)})")
        print(f"{d.parent.name if d.name == 'train' else d.name}, epoch {e}: "
              f"{correct}/{len(y)}{logged}")
        if args.swa_epochs > 0:
            readouts[f"{name}_swa"] = predict(mean_weights(d, connections, swa_epochs))
    np.savez(work_dir / "readouts.npz", y=y, subjects=subjects, indices=np.array(indices),
             **readouts)

    singles = [n for n in readouts if not n.endswith("_swa")]
    probabilities = {n: softmax(r) for n, r in readouts.items()}
    if len(singles) > 1:
        probabilities["ensemble"] = np.mean([probabilities[n] for n in singles], axis=0)
        if args.swa_epochs > 0:
            probabilities["ensemble_swa"] = np.mean(
                [probabilities[f"{n}_swa"] for n in singles], axis=0)
    correct = {n: p.argmax(axis=1) == y for n, p in probabilities.items()}

    if args.swa_epochs > 0:
        print(f"\n_swa: weights averaged over epochs {swa_epochs.start}-{swa_epochs.stop - 1}")
    width = max(len(n) for n in correct) + 1
    print(f"\n{'':<23}" +"".join(f"{n:>{width}}" for n in correct))
    rows = [("All", np.ones_like(y, dtype=bool))]
    rows += [(name, y == i) for i, name in enumerate(DVSGesture.classes)]
    rows += [(f"Subject {s}", subjects == s) for s in np.unique(subjects)]
    for label, mask in rows:
        print(f"{label:<16}{mask.sum():>4} of" +
              "".join(f"{correct[n][mask].sum():>{width}}" for n in correct))


if __name__ == "__main__":
    main()
