"""Accuracy of one run: validation at its best epoch, or the test set at its last epoch.

    python evaluate.py RUN_DIR [--test | --train] [--windows 3 --stride-ms 1000]

--train scores the training recordings without augmentation, at the last epoch.

With --windows, each recording is scored on up to that many windows (starting every
--stride-ms) and their softmax outputs are averaged.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from ml_genn.serialisers import Numpy
from ml_genn.utils.data import calc_max_spikes
from tonic.datasets import DVSGesture

from data import (COUNT_LEVELS, DATA_DIR, EVDOWNSAMPLING_PARAMS, NUM_CLASSES,
                  VALIDATION_SUBJECTS, crop_window, encode_recordings, input_channels,
                  load_dataset, split_train_validation, window_starts)
from model import (BATCH_SIZE, CHANNELS, HIDDEN_SIZE, MAX_DELAY_MS, TAU_MEM_MS, TAU_SYN_MS,
                   build_network, compile_for_inference, delay_connections)
from plots import train_dir


def read_metrics(run_dir):
    with open(run_dir / "metrics.csv") as f:
        return list(csv.DictReader(f))


def best_epoch(rows):
    best = max(rows, key=lambda row: (int(row["val_correct"]), -int(row["epoch"])))
    return int(best["epoch"])


def softmax(readout):
    e = np.exp(readout - readout.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    split_choice = parser.add_mutually_exclusive_group()
    split_choice.add_argument("--test", action="store_true")
    split_choice.add_argument("--train", action="store_true",
                              help="training recordings, without augmentation")
    parser.add_argument("--epoch", type=int, default=None,
                        help="default: best validation epoch, or the last one with --test")
    parser.add_argument("--windows", type=int, default=1)
    parser.add_argument("--stride-ms", type=float, default=1000.0)
    args = parser.parse_args()

    run_dir = train_dir(args.run_dir)
    config = json.loads((run_dir / "run_config.json").read_text())
    rows = read_metrics(run_dir)
    if config.get("train_all") and not (args.test or args.train):
        parser.error("This run trained on the validation subjects; use --test")
    if args.epoch is not None:
        epoch = args.epoch
    elif args.test or args.train:
        epoch = config["epochs"] - 1
    else:
        epoch = best_epoch(rows)

    window = config.get("aug_window_ms") or config.get("crop_ms")
    whole = args.windows > 1 or config.get("aug_window_ms") is not None
    if whole and window is None:
        parser.error("--windows needs a run trained on cropped recordings or windows")

    if args.test:
        dataset = load_dataset(args.data.resolve(), train=False)
        indices = list(range(len(dataset)))
    else:
        dataset = load_dataset(args.data.resolve(), train=True)
        train_indices, indices = split_train_validation(
            dataset, config.get("val_subjects", VALIDATION_SUBJECTS))
        if args.train:
            # same recordings as the training cache (without the validation subjects)
            indices = train_indices
    x, y, lengths = encode_recordings(dataset, indices, config["encoding"],
                                      trial_ms=config.get("trial_ms"),
                                      cache_dir=config.get("cache_dir"),
                                      crop_ms=None if whole else config.get("crop_ms"),
                                      evd_params=config.get("evd_params", EVDOWNSAMPLING_PARAMS),
                                      count_levels=config.get("count_levels", COUNT_LEVELS))

    timesteps = config["example_timesteps"]
    owner = np.arange(len(x))
    first = owner
    if whole:
        starts = [window_starts(n, window, args.stride_ms, args.windows) for n in lengths]
        counts = [len(s) for s in starts]
        owner = np.repeat(np.arange(len(x)), counts)
        first = np.concatenate(([0], np.cumsum(counts)[:-1]))
        x = [crop_window(s, t, window) for s, ts in zip(x, starts) for t in ts]
        print(f"{len(x)} windows of {window} ms, {np.mean(counts):.2f} per recording")
    elif lengths.max() > timesteps:
        print(f"Warning: {(lengths > timesteps).sum()} recordings are longer than the "
              f"{timesteps} ms training trial and will be truncated")

    network = build_network(BATCH_SIZE * calc_max_spikes(x), config.get("delay_layers", []),
                            config.get("max_delay_ms", MAX_DELAY_MS),
                            downsample=config.get("downsample", "pool"),
                            hidden=config.get("hidden", True),
                            tau_mem_ms=config.get("tau_mem_ms", TAU_MEM_MS),
                            tau_syn_ms=config.get("tau_syn_ms", TAU_SYN_MS),
                            tau_syn_conv_ms=config.get("tau_syn_conv_ms"),
                            channels=config.get("channels", CHANNELS),
                            synapse=config.get("synapse", "exponential"),
                            subtract_reset=config.get("subtract_reset", False),
                            readout=config.get("readout", "avg_var_exp_weight"),
                            readout_start_ms=config.get("readout_start_ms"),
                            input_channels=input_channels(
                                config["encoding"], config.get("count_levels", COUNT_LEVELS)),
                            recurrent_weight_sd=config.get("recurrent_weight_sd", 0.0),
                            adapt_beta=config.get("adapt_beta", 0.0),
                            adapt_tau_ms=config.get("adapt_tau_ms", 500.0),
                            hidden_size=config.get("hidden_size", HIDDEN_SIZE))
    network.load((epoch,), Numpy(str(run_dir / "checkpoints")))
    for connection in delay_connections(network):
        # same rounding as in training
        connection.connectivity.delay = np.clip(np.round(connection.connectivity.delay),
                                                0, connection.max_delay_steps)
    os.chdir(run_dir)
    compiled = compile_for_inference(network, timesteps)
    output_pop = network.populations[-1]
    with compiled:
        readout, _ = compiled.predict({network.populations[0]: x}, output_pop)
    scores = readout[output_pop]
    probabilities = np.zeros((len(y), NUM_CLASSES))
    np.add.at(probabilities, owner, softmax(scores))
    predicted = np.argmax(probabilities, axis=1)
    correct = predicted == y

    split = "Test" if args.test else "Train" if args.train else "Validation"
    if whole:
        first_correct = np.argmax(scores[first], axis=1) == y
        print(f"Epoch {epoch}: {split}, first window only {first_correct.sum()}/{len(y)} "
              f"({100 * first_correct.mean():.2f}%)")
    label = f"{args.windows} windows" if args.windows > 1 else "first window"
    print(f"Epoch {epoch}: {split}, {label} {correct.sum()}/{len(y)} "
          f"({100 * correct.mean():.2f}%)")
    if not (args.test or args.train):
        logged = next(r["val_correct"] for r in rows if int(r["epoch"]) == epoch)
        print(f"Logged during training: {logged}/{len(y)}")

    subjects = np.array([dataset.users[i] for i in indices])
    print("\nPer subject:")
    for subject in np.unique(subjects):
        mask = subjects == subject
        print(f"  subject {subject:2d}: {correct[mask].sum():3d}/{mask.sum():3d} "
              f"({100 * correct[mask].mean():.1f}%)")

    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    np.add.at(confusion, (y, predicted), 1)
    print("\nPer class:")
    for c, name in enumerate(DVSGesture.classes):
        print(f"  {c:2d} {name:<16} {confusion[c, c]:3d}/{confusion[c].sum():3d}")
    print("\nConfusion matrix (rows: true class, columns: predicted class):")
    print("     " + "".join(f"{c:4d}" for c in range(NUM_CLASSES)))
    for c in range(NUM_CLASSES):
        print(f"  {c:2d} " + "".join(f"{n:4d}" for n in confusion[c]))


if __name__ == "__main__":
    main()
