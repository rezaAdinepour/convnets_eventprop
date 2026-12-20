"""Accuracy of trained runs, one by one and as an ensemble (mean of their softmax outputs).

    python ensemble.py WORK_DIR RUN_DIR [RUN_DIR ...]            # validation recordings
    python ensemble.py WORK_DIR RUN_DIR [RUN_DIR ...] --test     # test set

Only runs trained on all training subjects (--train-all) go on the test set, unless
--split-runs is given (for analysis only). Each run is taken at its last epoch, at --epoch, or
at its best training or validation epoch. --swa-epochs N also scores the weights averaged over
the last N epochs. The readouts are saved in WORK_DIR/readouts.npz.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from ml_genn.utils.data import calc_max_spikes
from tonic.datasets import DVSGesture

from data import (CACHE_DIR, DATA_DIR, EVDOWNSAMPLING_PARAMS, encode_recordings, load_dataset,
                  split_train_validation)
from model import INFERENCE_BATCH_SIZE, compile_for_inference, network_from_config

PER_RUN = ("seed", "run", "config", "cache_dir", "run_dir", "init_epoch")


def load_run_config(run_dir, test, split_runs=False):
    config = json.loads((run_dir / "run_config.json").read_text())
    if bool(config.get("train_all")) != test and not (test and split_runs):
        raise SystemExit(f"{run_dir}: only runs trained on all training subjects go on the "
                         "test set, and only with --test")
    return config


def load_recordings(config, test, data_dir):
    """The validation (or test) recordings of a run, encoded as for its training."""
    cache_dir = config.get("cache_dir")
    if cache_dir is not None and not Path(cache_dir).is_dir():
        # a run from another machine; the cache key does not depend on the folder
        cache_dir = CACHE_DIR
    if test:
        dataset = load_dataset(data_dir.resolve(), train=False)
        indices = list(range(len(dataset)))
    else:
        dataset = load_dataset(data_dir.resolve(), train=True)
        _, indices = split_train_validation(dataset, config["val_subjects"])
    x, y, _ = encode_recordings(dataset, indices, config["encoding"],
                                cache_dir=cache_dir, crop_ms=config.get("crop_ms"),
                                evd_params=config.get("evd_params", EVDOWNSAMPLING_PARAMS))
    subjects = np.array([dataset.users[i] for i in indices])
    return x, y, subjects, indices


def best_epoch(run_dir, split):
    """Epoch with the highest accuracy on split ("train" or "val"), the first of any ties."""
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
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--split-runs", action="store_true",
                        help="with --test: also runs trained with a validation split")
    epoch = parser.add_mutually_exclusive_group()
    epoch.add_argument("--epoch", type=int, help="default: the last epoch")
    epoch.add_argument("--best-train-epoch", action="store_true",
                       help="each run at its epoch with the highest training accuracy")
    epoch.add_argument("--best-val-epoch", action="store_true",
                       help="each run at its epoch with the highest validation accuracy")
    parser.add_argument("--swa-epochs", type=int, default=0)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    best_split = "train" if args.best_train_epoch else "val" if args.best_val_epoch else None
    if best_split and args.swa_epochs > 0:
        parser.error("--best-train-epoch and --best-val-epoch do not go with --swa-epochs")
    if args.split_runs and not args.test:
        parser.error("--split-runs needs --test")

    run_dirs = [d.resolve() for d in args.run_dirs]
    configs = [load_run_config(d, args.test, args.split_runs) for d in run_dirs]
    # on the test set, runs validated on different subjects may go together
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
    x, y, subjects, indices = load_recordings(config, args.test, args.data)

    # build once: a second build would rename the layers
    network = network_from_config(config, INFERENCE_BATCH_SIZE * calc_max_spikes(x))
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
        readouts[name] = predict(mean_weights(d, connections, [e]))
        correct = (readouts[name].argmax(axis=1) == y).sum()
        print(f"{d.name}, epoch {e}: {100 * correct / len(y):.1f}%")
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
    print(f"\nRecordings right{'':<8}" + "".join(f"{n:>{width}}" for n in correct))
    rows = [("All", np.ones_like(y, dtype=bool))]
    rows += [(name, y == i) for i, name in enumerate(DVSGesture.classes)]
    rows += [(f"Subject {s}", subjects == s) for s in np.unique(subjects)]
    for label, mask in rows:
        print(f"{label:<16}{mask.sum():>4} of" +
              "".join(f"{correct[n][mask].sum():>{width}}" for n in correct))


if __name__ == "__main__":
    main()
