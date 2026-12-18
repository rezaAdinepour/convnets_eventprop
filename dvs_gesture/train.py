import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from ml_genn.callbacks import (Callback, Checkpoint, OptimiserParamSchedule, SpikeRecorder,
                               VarRecorder)
from ml_genn.serialisers import Numpy
from ml_genn.utils.data import calc_max_spikes

from data import (BETA, COUNT_LEVELS, ENCODINGS, RESULTS_DIR, TAU_ACCUMULATOR_MS, TAU_THETA_MS,
                  VALIDATION_SUBJECTS, augment_spikes, augmentation_growth, blend_spikes,
                  count_level_spikes, crop_window, max_window_spikes, peak_window_spikes,
                  random_windows, encode_recordings, input_channels, load_dataset,
                  max_spikes_per_neuron, split_train_validation)
from model import (BATCH_SIZE, CHANNELS, DELAY_LEARNING_RATE, GRAD_LIMIT, HIDDEN_SIZE,
                   INIT_DELAY_MS,
                   LAYER_NAMES, DOWNSAMPLING, LEARNING_RATE, MAX_DELAY_MS, MAX_SPIKES,
                   REG_STRENGTH, REG_TARGET, SEED, SPIKING_WEIGHT_SD, SYNAPSES, READOUTS,
                   TAU_MEM_MS, TAU_SYN_MS, ADAPT_TAU_MS, build_network, compile_for_training,
                   delay_connections, load_arfa_conv, load_weights)

LR_SCHEDULES = ("constant", "cosine", "plateau")
PLATEAU_MONITORS = ("validation", "train_loss")
# both scores are noisy from epoch to epoch, so the plateau rule compares 5-epoch means
PLATEAU_WINDOW = 5
ACTIVITY_FIELDS = ["epoch", "split", "layer", "mean_per_neuron", "max_per_neuron",
                   "silent_fraction", "sd_across_neurons", "p5_per_neuron", "p50_per_neuron",
                   "p95_per_neuron"]


def activity_stats(counts):
    counts = np.asarray(counts)  # (recordings, neurons)
    per_neuron = counts.mean(axis=0)
    p5, p50, p95 = np.percentile(per_neuron, (5, 50, 95))
    return dict(mean_per_neuron=per_neuron.mean(), max_per_neuron=int(counts.max()),
                silent_fraction=np.mean(counts.sum(axis=0) == 0),
                sd_across_neurons=per_neuron.std(), p5_per_neuron=p5, p50_per_neuron=p50,
                p95_per_neuron=p95)


def load_config(path, run=None):
    # "base": config this one overrides, "runs": per-run overrides
    config = json.loads(path.read_text())
    base, runs = config.pop("base", None), config.pop("runs", None)
    if base is not None:
        config = {**load_config(path.parent / base), **config}
    if runs is None:
        if run is not None:
            raise ValueError(f"{path} has no runs, so --run {run} is not possible")
        return config
    if run not in runs:
        raise ValueError(f"{path} needs --run, one of: {', '.join(runs)}")
    return {**config, **runs[run]}


def apply_config(parser, config):
    actions = {action.dest: action for action in parser._actions if action.option_strings}
    for key, value in config.items():
        action = actions.get(key)
        if action is None or key in ("config", "run", "help"):
            parser.error(f"Unknown config setting {key!r}")
        values = value if isinstance(value, list) else [value]
        if isinstance(action.nargs, int) and action.nargs > 0 and len(values) != action.nargs:
            parser.error(f"Config setting {key!r} needs {action.nargs} values")
        if action.choices is not None and any(v not in action.choices for v in values):
            parser.error(f"Config setting {key!r} must be one of {list(action.choices)}")
    parser.set_defaults(**config)


class LRSchedule:
    """Factor on the lr per epoch: warm-up, then constant, cosine, or cut when a score stalls."""

    def __init__(self, schedule, epochs, warmup_epochs, patience=10, drop=0.5):
        self.schedule, self.epochs, self.warmup_epochs = schedule, epochs, warmup_epochs
        self.patience, self.drop = patience, drop
        self.scale, self.previous = 1.0, 1.0
        self.scores, self.best, self.waited = [], None, 0

    def factor(self, epoch):
        if epoch < self.warmup_epochs:
            return (epoch + 1) / self.warmup_epochs
        if self.schedule == "cosine":
            return 0.5 * (1.0 + np.cos(np.pi * (epoch - self.warmup_epochs)
                                       / (self.epochs - self.warmup_epochs)))
        return self.scale

    def callback(self):
        # scales every optimiser by the same ratio, so the weight/delay lr ratio stays
        def func(epoch, alpha):
            return alpha * self.factor(epoch) / self.previous
        return OptimiserParamSchedule("alpha", func)

    def end_epoch(self, epoch, score):
        """score: higher is better. Returns a note when the lr was cut."""
        self.previous = self.factor(epoch)
        if self.schedule != "plateau" or epoch < self.warmup_epochs:
            return ""
        self.scores.append(score)
        if len(self.scores) < PLATEAU_WINDOW:
            return ""
        mean = float(np.mean(self.scores[-PLATEAU_WINDOW:]))
        if self.best is None or mean > self.best:
            self.best, self.waited = mean, 0
            return ""
        self.waited += 1
        if self.waited < self.patience:
            return ""
        self.scale *= self.drop
        self.waited = 0
        return f", lr cut to {self.scale:g} of the base after {self.patience} epochs without progress"


class CSVLog:
    def __init__(self, filename, fieldnames):
        self.filename = filename
        self.fieldnames = fieldnames
        with open(filename, "w", newline="") as f:
            csv.DictWriter(f, fieldnames).writeheader()

    def write(self, **row):
        with open(self.filename, "a", newline="") as f:
            csv.DictWriter(f, self.fieldnames).writerow(row)


class AdjointLimitLog(Callback):
    def __init__(self, log, hidden_layers):
        self.log = log
        self.hidden_layers = hidden_layers
        self.blocked = []

    def create_state(self, compiled_network, **kwargs):
        self.pops = [compiled_network.neuron_populations[layer] for layer in self.hidden_layers]
        self.zero = np.zeros(len(self.pops))
        self.batches = 0
        return compiled_network

    def on_batch_end(self, compiled_network, batch, metrics):
        # batch 0 has no backward pass yet
        if batch == 0:
            return
        for i, pop in enumerate(self.pops):
            abs_sum = pop.vars["LambdavAbsSum"]
            abs_sum.pull_from_device()
            self.zero[i] += np.mean(abs_sum.view == 0)
        self.batches += 1

    def on_epoch_end(self, compiled_network, epoch, metrics):
        # a zero limit never recovers
        self.blocked = []
        for layer, pop, zero in zip(self.hidden_layers, self.pops, self.zero):
            limit = pop.vars["LambdavLimit"]
            limit.pull_from_device()
            limit = float(np.max(limit.values))
            self.log.write(epoch=epoch, layer=layer.name, limit=limit,
                           zero_fraction=zero / max(self.batches, 1))
            if limit == 0.0:
                self.blocked.append(layer.name)


class BackwardLimitRecorder(Callback):
    def __init__(self, hidden_layers):
        self.hidden_layers = hidden_layers
        self.limits = {}

    def create_state(self, compiled_network, **kwargs):
        return compiled_network

    def on_batch_begin(self, compiled_network, batch):
        if batch == 1:
            for layer in self.hidden_layers:
                limit = compiled_network.neuron_populations[layer].vars["LambdavLimit"]
                limit.pull_from_device()
                self.limits[layer.name] = np.max(limit.values)


class DelayLog(Callback):
    def __init__(self, log, connections):
        self.log = log
        self.connections = connections

    def create_state(self, compiled_network, **kwargs):
        self.pops = [compiled_network.connection_populations[c] for c in self.connections]
        return compiled_network

    def on_epoch_end(self, compiled_network, epoch, metrics):
        for connection, pop in zip(self.connections, self.pops):
            delay = pop.vars["delay"]
            delay.pull_from_device()
            d = np.asarray(delay.values, dtype=float).ravel()
            self.log.write(epoch=epoch, layer=connection.target().name, count=d.size,
                           mean=d.mean(), sd=d.std(), p50=np.median(d), p95=np.percentile(d, 95),
                           at_zero=np.mean(d <= 0.5),
                           at_max=np.mean(d >= connection.max_delay_steps - 0.5))


class TauLog(Callback):
    # keeps the learned tau_mem inside the clamp range and logs it
    def __init__(self, log, pops, clamp):
        self.log = log
        self.pops = pops
        self.clamp = clamp

    def create_state(self, compiled_network, **kwargs):
        self.vars = [compiled_network.neuron_populations[p].vars["tau_mem"] for p in self.pops]
        return compiled_network

    def on_batch_end(self, compiled_network, batch, metrics):
        for var in self.vars:
            var.pull_from_device()
            np.clip(var.view, *self.clamp, out=var.view)
            var.push_to_device()

    def on_epoch_end(self, compiled_network, epoch, metrics):
        for pop, var in zip(self.pops, self.vars):
            var.pull_from_device()
            tau = np.asarray(var.values, dtype=float).ravel()
            p5, p50, p95 = np.percentile(tau, (5, 50, 95))
            self.log.write(epoch=epoch, layer=pop.name, mean=tau.mean(), sd=tau.std(), p5=p5,
                           p50=p50, p95=p95, at_min=np.mean(tau <= self.clamp[0]),
                           at_max=np.mean(tau >= self.clamp[1]))


def aug_strength(epoch, epochs, anneal_epochs):
    """Full augmentation, then linearly down to none over the last anneal_epochs epochs."""
    left = epochs - 1 - epoch
    if anneal_epochs == 0 or left >= anneal_epochs:
        return 1.0
    return left / anneal_epochs


def initial_tau(n, tau_init, tau_mem_ms, rng):
    if tau_init is None:
        return np.full(n, tau_mem_ms)
    low, high = tau_init
    return np.exp(rng.uniform(np.log(low), np.log(high), n))


def lambda_recorders(layers, batch_size):
    # lane 0 of batch 1 is the backward pass of the first example
    return [VarRecorder(layer, "Lambdav", key=("lambda", layer.name),
                        example_filter=[batch_size]) for layer in layers]


def log_lambda_trace(log, epoch, data, limits, layers):
    for layer in layers:
        lam = np.abs(data[("lambda", layer.name)][0])  # (timesteps, neurons)
        spikes = int(np.sum(data[("train", layer.name)][0]))
        limit = limits[layer.name]
        clipped = int(np.sum(lam == limit)) if limit > 0 else 0
        nonzero = lam[lam > 0]
        log.write(epoch=epoch, layer=layer.name, limit=float(limit), forward_spikes=spikes,
                  zero_fraction=np.mean(lam == 0),
                  zero_neurons=np.mean(lam.max(axis=0) == 0),
                  clipped_jumps=clipped, clipped_per_spike=clipped / max(spikes, 1),
                  median_nonzero=float(np.median(nonzero)) if nonzero.size else 0.0,
                  max_abs=float(lam.max()))


def spike_recorders(layers, split, num_examples):
    # skip the padding of the last batch
    return [SpikeRecorder(layer, key=(split, layer.name), record_counts=True,
                          example_filter=np.arange(num_examples))
            for layer in layers]


def log_spike_counts(log, epoch, split, recordings, layers):
    for layer in layers:
        counts = recordings[(split, layer.name)]  # (examples, neurons)
        log.write(epoch=epoch, split=split, layer=layer.name, **activity_stats(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--config", type=Path, default=None,
                        help="JSON settings; command-line options override them")
    parser.add_argument("--run", default=None)
    parser.add_argument("--encoding", choices=ENCODINGS, default="occupancy")
    parser.add_argument("--count-levels", type=int, default=COUNT_LEVELS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-spikes", type=int, default=MAX_SPIKES, help="spike ring per neuron")
    parser.add_argument("--grad-limit", type=float, default=GRAD_LIMIT)
    parser.add_argument("--reg-target", type=float, default=REG_TARGET,
                        help="spikes per neuron per trial")
    parser.add_argument("--reg-target-conv", type=float, default=None,
                        help="own target for conv1-conv3 (default: --reg-target)")
    parser.add_argument("--reg-strength", type=float, nargs=2, default=REG_STRENGTH,
                        metavar=("BELOW", "ABOVE"))
    parser.add_argument("--reg-strength-conv", type=float, nargs=2, default=None,
                        metavar=("BELOW", "ABOVE"),
                        help="own strength for conv1-conv3 (default: --reg-strength)")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--trial-ms", type=int, default=None,
                        help="compress each recording to this length")
    length.add_argument("--crop-ms", type=int, default=None,
                        help="keep only the first N ms")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train-all", action="store_true", help="no validation split")
    parser.add_argument("--test-every-epoch", action="store_true",
                        help="with --train-all: evaluate the test set after every epoch, the "
                             "protocol of Arfa et al. (an analysis; never choose settings by it)")
    parser.add_argument("--val-subjects", type=int, nargs="+", default=list(VALIDATION_SUBJECTS))
    parser.add_argument("--lambda-epochs", type=int, nargs="*", default=[])
    parser.add_argument("--delay-layers", nargs="*", choices=LAYER_NAMES, default=[])
    parser.add_argument("--max-delay-ms", type=float, default=MAX_DELAY_MS)
    parser.add_argument("--init-delay-ms", type=float, default=INIT_DELAY_MS)
    parser.add_argument("--delay-lr", type=float, default=DELAY_LEARNING_RATE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--output-lr-factor", type=float, default=1.0)
    parser.add_argument("--conv-lr-factor", type=float, default=1.0,
                        help="scales the lr of the conv1-3 weights")
    parser.add_argument("--channels", type=int, nargs=3, default=CHANNELS,
                        metavar=("CONV1", "CONV2", "CONV3"))
    parser.add_argument("--lr-schedule", choices=LR_SCHEDULES, default="constant")
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--plateau-monitor", choices=PLATEAU_MONITORS, default="validation",
                        help="plateau: score whose 5-epoch mean has to improve")
    parser.add_argument("--plateau-patience", type=int, default=10,
                        help="plateau: epochs without improvement before the lr is cut")
    parser.add_argument("--plateau-drop", type=float, default=0.5,
                        help="plateau: factor on the lr at each cut")
    parser.add_argument("--downsample", choices=DOWNSAMPLING, default="pool")
    parser.add_argument("--no-hidden", action="store_true")
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--tau-mem-ms", type=float, default=TAU_MEM_MS)
    parser.add_argument("--tau-syn-ms", type=float, default=TAU_SYN_MS)
    parser.add_argument("--tau-syn-conv-ms", type=float, default=None,
                        help="tau_syn of the synapses into conv1-3 (default: --tau-syn-ms)")
    parser.add_argument("--synapse", choices=SYNAPSES, default="exponential")
    parser.add_argument("--subtract-reset", action="store_true")
    parser.add_argument("--readout", choices=list(READOUTS), default="avg_var_exp_weight")
    parser.add_argument("--readout-start-ms", type=float, default=None,
                        help="readout only from this time to the trial end; default: whole trial")
    parser.add_argument("--spiking-weight-sd", type=float, default=SPIKING_WEIGHT_SD)
    parser.add_argument("--recurrent-weight-sd", type=float, default=0.0, help="0: none")
    parser.add_argument("--adapt-beta", type=float, default=0.0,
                        help="adaptive threshold in hidden, 0: plain LIF")
    parser.add_argument("--adapt-tau-ms", type=float, default=ADAPT_TAU_MS)
    parser.add_argument("--evd-tau-theta-ms", type=float, default=TAU_THETA_MS)
    parser.add_argument("--evd-tau-accumulator-ms", type=float, default=TAU_ACCUMULATOR_MS)
    parser.add_argument("--evd-beta", type=float, default=BETA)
    parser.add_argument("--aug-shift-px", type=float, default=0.0)
    parser.add_argument("--aug-zoom", type=float, nargs=2, default=(1.0, 1.0))
    parser.add_argument("--aug-rotate-deg", type=float, default=0.0)
    parser.add_argument("--aug-window-ms", type=int, default=None,
                        help="train on random windows of this length (needs whole recordings)")
    parser.add_argument("--aug-stretch", type=float, nargs=2, default=(1.0, 1.0),
                        metavar=("LOW", "HIGH"), help="random time stretch of the windows")
    parser.add_argument("--aug-blend", type=float, default=0.0,
                        help="share of training recordings replaced by a same-class blend")
    parser.add_argument("--aug-anneal-epochs", type=int, default=0,
                        help="augmentation fades out over the last N epochs (none in the last)")
    parser.add_argument("--freeze", nargs="*", choices=("conv1", "conv2", "conv3", "hidden"),
                        default=[], help="layers whose input weights stay at their start values")
    parser.add_argument("--conv-init", choices=("random", "arfa"), default="random",
                        help="arfa: conv kernels of Arfa et al. (16/16/8)")
    parser.add_argument("--arfa-scale", type=float, default=1.0,
                        help="factor on the Arfa et al. kernels (their rms is about 0.2)")
    parser.add_argument("--init-run", type=Path, default=None,
                        help="start --init-layers from the last weights of this run (a folder, or "
                             "its name in the results folder)")
    parser.add_argument("--init-layers", nargs="+", default=["conv1", "conv2", "conv3"],
                        choices=("conv1", "conv2", "conv3", "hidden", "output"))
    parser.add_argument("--tau-layers", nargs="*", choices=("conv1", "conv2", "conv3", "hidden"),
                        default=[], help="layers with their own tau_mem per neuron")
    parser.add_argument("--tau-init", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                        help="log-uniform start in ms (default: all --tau-mem-ms)")
    parser.add_argument("--tau-lr", type=float, default=0.0, help="0: tau_mem stays fixed")
    parser.add_argument("--tau-clamp", type=float, nargs=2, default=(5.0, 500.0),
                        metavar=("LOW", "HIGH"))

    known, _ = parser.parse_known_args()
    if known.config is not None:
        try:
            apply_config(parser, load_config(known.config, known.run))
        except ValueError as error:
            parser.error(str(error))
    elif known.run is not None:
        parser.error("--run needs --config")
    args = parser.parse_args()
    args.reg_strength = tuple(args.reg_strength)
    if args.reg_strength_conv is not None:
        args.reg_strength_conv = tuple(args.reg_strength_conv)
    if args.seed == 0:
        parser.error("--seed 0 makes GeNN pick a random seed")
    if args.delay_layers and not 0 < args.init_delay_ms <= args.max_delay_ms:
        parser.error("--init-delay-ms must be in (0, --max-delay-ms]")
    if not 0 <= args.warmup_epochs < args.epochs:
        parser.error("--warmup-epochs must be in [0, --epochs)")
    if args.plateau_patience < 1 or not 0 < args.plateau_drop < 1:
        parser.error("--plateau-patience must be >= 1 and --plateau-drop in (0, 1)")
    if args.lr_schedule == "plateau" and args.plateau_monitor == "validation" and args.train_all:
        parser.error("--plateau-monitor validation needs a validation split (use train_loss)")
    if (args.lr_schedule == "plateau" and args.plateau_monitor == "train_loss"
            and args.readout_start_ms is not None):
        parser.error("--plateau-monitor train_loss needs the readout over the whole trial")
    args.aug_zoom = tuple(args.aug_zoom)
    if (args.aug_shift_px < 0 or args.aug_rotate_deg < 0
            or not 0 < args.aug_zoom[0] <= args.aug_zoom[1]):
        parser.error("--aug-shift-px and --aug-rotate-deg must be >= 0, "
                     "--aug-zoom needs 0 < low <= high")
    args.channels = tuple(args.channels)
    if args.conv_init == "arfa" and (args.channels != (16, 16, 8) or args.downsample != "pool"
                                     or input_channels(args.encoding, args.count_levels) != 2):
        parser.error("--conv-init arfa needs --channels 16 16 8, pooling and 2 input channels")
    if args.arfa_scale <= 0:
        parser.error("--arfa-scale must be > 0")
    if args.init_run is not None:
        if args.conv_init != "random":
            parser.error("give --init-run or --conv-init, not both")
        # a name is looked up in the results folder; absolute paths stay as they are
        args.init_run = (RESULTS_DIR / args.init_run).resolve()
        other = json.loads((args.init_run / "run_config.json").read_text())
        for name in ("channels", "hidden_size", "val_subjects"):
            if list(np.atleast_1d(other[name])) != list(np.atleast_1d(getattr(args, name))):
                parser.error(f"--init-run has another {name}: {other[name]}")
        if other["train_all"] or args.train_all:
            parser.error("--init-run needs runs with a validation split")
        init_epoch = other["epochs"] - 1
    if args.conv_lr_factor <= 0:
        parser.error("--conv-lr-factor must be > 0 (use --freeze for 0)")
    if (args.output_lr_factor <= 0 or min(args.channels) < 1 or args.count_levels < 1
            or args.batch_size < 1 or args.recurrent_weight_sd < 0 or args.hidden_size < 1):
        parser.error("--output-lr-factor must be > 0, --channels, --count-levels, "
                     "--batch-size and --hidden-size >= 1, --recurrent-weight-sd >= 0")
    if args.recurrent_weight_sd > 0 and args.no_hidden:
        parser.error("--recurrent-weight-sd needs the hidden layer")
    args.aug_stretch = tuple(args.aug_stretch)
    if args.test_every_epoch and (not args.train_all or args.aug_window_ms is not None):
        parser.error("--test-every-epoch needs --train-all and no --aug-window-ms")
    if args.aug_window_ms is not None and (args.crop_ms is not None or args.trial_ms is not None):
        parser.error("--aug-window-ms needs whole recordings: set crop_ms and trial_ms to null")
    if args.readout_start_ms is not None and not 0 < args.readout_start_ms < (args.crop_ms or 0):
        parser.error("--readout-start-ms must lie inside the cropped trial (0 < start < crop_ms)")
    if not 0 < args.aug_stretch[0] <= args.aug_stretch[1]:
        parser.error("--aug-stretch needs 0 < low <= high")
    args.tau_clamp = tuple(args.tau_clamp)
    if args.tau_init is not None:
        args.tau_init = tuple(args.tau_init)
        if not args.tau_clamp[0] <= args.tau_init[0] <= args.tau_init[1] <= args.tau_clamp[1]:
            parser.error("--tau-init must lie inside --tau-clamp")
    if args.tau_lr < 0 or not 0 < args.tau_clamp[0] < args.tau_clamp[1]:
        parser.error("--tau-lr must be >= 0 and --tau-clamp needs 0 < low < high")
    if args.no_hidden and "hidden" in args.tau_layers:
        parser.error("--tau-layers hidden needs the hidden layer")
    if not 0 <= args.aug_blend <= 1:
        parser.error("--aug-blend must be in [0, 1]")
    if args.reg_target_conv is not None and args.reg_target_conv <= 0:
        parser.error("--reg-target-conv must be > 0")
    if args.adapt_beta < 0 or args.adapt_tau_ms <= 0:
        parser.error("--adapt-beta must be >= 0 and --adapt-tau-ms > 0")
    if args.adapt_beta > 0 and (args.no_hidden or args.subtract_reset
                                or "hidden" in args.tau_layers):
        parser.error("--adapt-beta needs the hidden layer, the plain reset and no hidden tau")
    augment = args.aug_shift_px > 0 or args.aug_rotate_deg > 0 or args.aug_zoom != (1.0, 1.0)
    if not 0 <= args.aug_anneal_epochs <= args.epochs:
        parser.error("--aug-anneal-epochs must be between 0 and --epochs")
    if args.aug_anneal_epochs and not (augment or args.aug_blend > 0):
        parser.error("--aug-anneal-epochs needs some augmentation to fade out")

    np.random.seed(args.seed)
    config_path = str(args.config.resolve()) if args.config else None
    if config_path:
        print(f"Config: {config_path}" + (f", run {args.run}" if args.run else ""))

    dataset = load_dataset(args.data_root.resolve(), train=True)
    train_idx, val_idx = split_train_validation(dataset, args.val_subjects)
    cache_dir = args.cache_dir.resolve() if args.cache_dir else None
    evd_params = (args.evd_tau_theta_ms, args.evd_tau_accumulator_ms, args.evd_beta)
    train_x, train_y, train_len = encode_recordings(dataset, train_idx, args.encoding,
                                                    "Encoding training", args.trial_ms,
                                                    cache_dir, args.crop_ms, evd_params,
                                                    args.count_levels)
    val_x, val_y, val_len = encode_recordings(dataset, val_idx, args.encoding,
                                              "Encoding validation", args.trial_ms,
                                              cache_dir, args.crop_ms, evd_params,
                                              args.count_levels)
    # the test set takes the place of the validation split (the final runs have none)
    test_len = np.zeros(1, dtype=int)
    if args.test_every_epoch:
        test_set = load_dataset(args.data_root.resolve(), train=False)
        test_x, test_y, test_len = encode_recordings(test_set, list(range(len(test_set))),
                                                     args.encoding, "Encoding test",
                                                     args.trial_ms, cache_dir, args.crop_ms,
                                                     evd_params, args.count_levels)

    window = args.aug_window_ms
    if window is None:
        example_timesteps = int(max(train_len.max(), val_len.max(), test_len.max()))
    else:
        example_timesteps = window
    if args.train_all:
        train_x = train_x + val_x
        train_y = np.concatenate((train_y, val_y))
        train_len = np.concatenate((train_len, val_len))
        val_x, val_y = [], val_y[:0]
        if args.test_every_epoch:
            val_x, val_y = test_x, test_y
    held_out = "test" if args.test_every_epoch else "validation"
    growth = augmentation_growth(args.aug_zoom, args.aug_rotate_deg) if augment else 1
    if window is None:
        input_spikes = calc_max_spikes(train_x + val_x)
        peak_input = max_spikes_per_neuron(train_x + val_x)
    else:
        # validation always sees the first window
        val_x = [crop_window(s, 0.0, window) for s in val_x]
        span = window / args.aug_stretch[0]
        input_spikes = max(max_window_spikes(train_x, span), max_window_spikes(val_x, window))
        peak_input = max(peak_window_spikes(train_x, span), peak_window_spikes(val_x, window))
    input_buffer = args.batch_size * input_spikes * growth
    if args.test_every_epoch:
        print(f"Train: {len(train_x)}, test after every epoch: {len(val_x)}, "
              f"encoding: {args.encoding}")
    else:
        print(f"Train: {len(train_x)}, validation: {len(val_x)} (subjects "
              f"{', '.join(map(str, args.val_subjects))}), encoding: {args.encoding}")
    if window is not None:
        print(f"Random {window} ms windows, time stretch {args.aug_stretch[0]}-"
              f"{args.aug_stretch[1]}")
    print(f"Trial: {example_timesteps} ms, input buffer: {input_buffer} spikes, "
          f"busiest input neuron: {peak_input} spikes per gesture")
    if args.encoding == "counts":
        levels = count_level_spikes(train_x, args.count_levels)
        print("Training input spikes per count level (count >= k, % of k = 1): " +
              ", ".join(f"{k + 1}: {n} ({100 * n / levels[0]:.1f}%)"
                        for k, n in enumerate(levels)))
    if augment:
        print(f"Augmentation: shift +-{args.aug_shift_px} px, zoom {args.aug_zoom[0]}-"
              f"{args.aug_zoom[1]}, rotation +-{args.aug_rotate_deg} deg")
    if args.aug_blend > 0:
        print(f"Blend: {args.aug_blend:.0%} of the training recordings each epoch")
    if args.aug_anneal_epochs:
        print(f"Augmentation fades out over the last {args.aug_anneal_epochs} epochs")
    if args.freeze:
        print("Frozen (weights stay at their start values): " + ", ".join(args.freeze))
    if args.conv_lr_factor != 1.0:
        print(f"Conv lr: {args.conv_lr_factor} x {args.lr}")
    if args.conv_init == "arfa":
        print(f"Conv start: kernels of Arfa et al. x {args.arfa_scale}")
    if args.init_run is not None:
        print(f"Start weights of {', '.join(args.init_layers)}: {args.init_run.name}, "
              f"epoch {init_epoch}")
    if args.lr_schedule == "plateau":
        print(f"LR: {args.lr}, x{args.plateau_drop} whenever the 5-epoch mean of "
              f"{args.plateau_monitor.replace('_', ' ')} has not improved for "
              f"{args.plateau_patience} epochs")
    if args.readout_start_ms is not None:
        print(f"Readout: {args.readout} from {args.readout_start_ms:g} ms to the trial end")
    augment_rng = np.random.default_rng(args.seed)

    if 2 * peak_input + 2 > args.max_spikes:
        raise ValueError(f"An input neuron fires {peak_input} times; "
                         f"--max-spikes {args.max_spikes} must be at least {2 * peak_input + 2}")

    if (args.run_dir / "metrics.csv").exists():
        parser.error(f"{args.run_dir} already holds a run")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(args.run_dir)

    Path("run_config.json").write_text(json.dumps(dict(
        encoding=args.encoding, count_levels=args.count_levels, trial_ms=args.trial_ms,
        crop_ms=args.crop_ms, epochs=args.epochs,
        example_timesteps=example_timesteps,
        input_buffer=input_buffer, batch_size=args.batch_size, max_spikes=args.max_spikes,
        grad_limit=args.grad_limit, reg_target=args.reg_target,
        reg_target_conv=args.reg_target_conv,
        reg_strength=args.reg_strength, seed=args.seed, train_all=args.train_all,
        test_every_epoch=args.test_every_epoch,
        reg_strength_conv=args.reg_strength_conv,
        val_subjects=args.val_subjects,
        lambda_epochs=args.lambda_epochs, delay_layers=args.delay_layers,
        max_delay_ms=args.max_delay_ms, init_delay_ms=args.init_delay_ms,
        delay_lr=args.delay_lr, lr=args.lr, output_lr_factor=args.output_lr_factor,
        conv_lr_factor=args.conv_lr_factor, conv_init=args.conv_init,
        arfa_scale=args.arfa_scale,
        init_run=str(args.init_run) if args.init_run else None, init_layers=args.init_layers,
        channels=args.channels, lr_schedule=args.lr_schedule,
        warmup_epochs=args.warmup_epochs, plateau_monitor=args.plateau_monitor,
        plateau_patience=args.plateau_patience, plateau_drop=args.plateau_drop,
        downsample=args.downsample,
        hidden=not args.no_hidden, tau_mem_ms=args.tau_mem_ms, tau_syn_ms=args.tau_syn_ms,
        tau_syn_conv_ms=args.tau_syn_conv_ms,
        synapse=args.synapse, subtract_reset=args.subtract_reset, readout=args.readout,
        spiking_weight_sd=args.spiking_weight_sd, recurrent_weight_sd=args.recurrent_weight_sd,
        adapt_beta=args.adapt_beta, adapt_tau_ms=args.adapt_tau_ms,
        evd_params=evd_params,
        aug_shift_px=args.aug_shift_px, aug_zoom=args.aug_zoom,
        aug_rotate_deg=args.aug_rotate_deg,
        aug_window_ms=args.aug_window_ms, aug_stretch=args.aug_stretch,
        tau_layers=args.tau_layers, tau_init=args.tau_init, tau_lr=args.tau_lr,
        tau_clamp=args.tau_clamp, freeze=args.freeze, aug_blend=args.aug_blend,
        aug_anneal_epochs=args.aug_anneal_epochs,
        hidden_size=args.hidden_size, readout_start_ms=args.readout_start_ms,
        config=config_path, run=args.run,
        cache_dir=str(cache_dir) if cache_dir else None), indent=2))

    network = build_network(input_buffer, args.delay_layers, args.max_delay_ms,
                            args.init_delay_ms, args.downsample, not args.no_hidden,
                            args.tau_mem_ms, args.tau_syn_ms, args.spiking_weight_sd,
                            args.channels, args.synapse, args.subtract_reset, args.readout,
                            input_channels(args.encoding, args.count_levels),
                            args.recurrent_weight_sd, args.adapt_beta, args.adapt_tau_ms,
                            args.hidden_size, args.readout_start_ms, args.tau_syn_conv_ms)
    if args.conv_init == "arfa":
        load_arfa_conv(network, args.arfa_scale)
    if args.init_run is not None:
        load_weights(network, args.init_run / "checkpoints", init_epoch, args.init_layers)
    print("Layers: " + ", ".join(f"{p.name} {p.shape}" for p in network.populations))
    print("Connections: " + ", ".join(c.name for c in network.connections))
    input_pop, output_pop = network.populations[0], network.populations[-1]
    hidden_layers = network.populations[1:-1]
    tau_pops = [p for p in hidden_layers if p.name in args.tau_layers]
    tau_rng = np.random.default_rng([args.seed, 1])
    for pop in tau_pops:
        pop.neuron.tau_mem = initial_tau(int(np.prod(pop.shape)), args.tau_init,
                                         args.tau_mem_ms, tau_rng)
    compiled = compile_for_training(network, example_timesteps, args.grad_limit,
                                    args.reg_strength, args.reg_target, args.seed,
                                    args.delay_lr, args.lr, args.output_lr_factor,
                                    args.batch_size, args.max_spikes, tau_pops, args.tau_lr,
                                    args.reg_target_conv, frozen=args.freeze,
                                    conv_lr_factor=args.conv_lr_factor,
                                    conv_reg_strength=args.reg_strength_conv)

    metrics_log = CSVLog("metrics.csv", ["epoch", "train_correct", "train_total", "train_loss",
                                         "val_correct", "val_total", "seconds", "lr"]
                         + (["test_correct", "test_total"] if args.test_every_epoch else []))
    spikes_log = CSVLog("spikes.csv", ACTIVITY_FIELDS)
    limit_log = CSVLog("adjoint_limits.csv", ["epoch", "layer", "limit", "zero_fraction"])
    if args.lambda_epochs:
        lambda_log = CSVLog("lambda_trace.csv", [
            "epoch", "layer", "limit", "forward_spikes", "zero_fraction", "zero_neurons",
            "clipped_jumps", "clipped_per_spike", "median_nonzero", "max_abs"])
    delay_log = None
    if args.delay_layers:
        delay_log = CSVLog("delays.csv", ["epoch", "layer", "count", "mean", "sd", "p50",
                                          "p95", "at_zero", "at_max"])
    tau_log = None
    if tau_pops:
        tau_log = CSVLog("tau.csv", ["epoch", "layer", "mean", "sd", "p5", "p50", "p95",
                                     "at_min", "at_max"])
    checkpoint = Checkpoint(Numpy("checkpoints"))
    lr = LRSchedule(args.lr_schedule, args.epochs, args.warmup_epochs, args.plateau_patience,
                    args.plateau_drop)
    schedule = lr.callback()

    with compiled:
        compiled.save(("initial",), Numpy("checkpoints"))
        for epoch in range(args.epochs):
            start = perf_counter()
            epoch_lr = args.lr * lr.factor(epoch)
            epoch_x, kept = train_x, ""
            if window is not None:
                epoch_x = random_windows(train_x, train_len, window, augment_rng,
                                         args.aug_stretch)
            # until the fade-out starts the random draws are the same as without it
            strength = aug_strength(epoch, args.epochs, args.aug_anneal_epochs)
            if args.aug_blend > 0 and strength > 0:
                epoch_x = blend_spikes(epoch_x, train_y, augment_rng, args.aug_blend * strength,
                                       example_timesteps)
            if augment and strength > 0:
                before = sum(len(s.spike_times) for s in epoch_x)
                zoom = (args.aug_zoom if strength == 1 else
                        tuple(1.0 + strength * (z - 1.0) for z in args.aug_zoom))
                epoch_x = augment_spikes(epoch_x, augment_rng, args.aug_shift_px * strength,
                                         zoom, args.aug_rotate_deg * strength)
                kept = sum(len(s.spike_times) for s in epoch_x) / before
                kept = f", augmented input keeps {kept:.1%} of the spikes"
            if strength < 1:
                kept += f", augmentation at {strength:.0%}"
            if args.batch_size * calc_max_spikes(epoch_x) > input_buffer:
                raise ValueError(f"Augmented input needs more than {input_buffer} spikes")
            limit_logger = AdjointLimitLog(limit_log, hidden_layers)
            callbacks = ["batch_progress_bar", checkpoint, schedule, limit_logger,
                         *spike_recorders(hidden_layers, "train", len(train_x))]
            if delay_log is not None:
                callbacks.append(DelayLog(delay_log, delay_connections(network)))
            if tau_log is not None:
                callbacks.append(TauLog(tau_log, tau_pops, args.tau_clamp))
            trace = epoch in args.lambda_epochs
            if trace:
                limit_recorder = BackwardLimitRecorder(hidden_layers)
                callbacks += [limit_recorder, *lambda_recorders(hidden_layers, args.batch_size)]
            if args.train_all and not args.test_every_epoch:
                train_metrics, train_data = compiled.train(
                    {input_pop: epoch_x}, {output_pop: train_y},
                    num_epochs=1, start_epoch=epoch, shuffle=True, callbacks=callbacks)
                val_metrics, val_data = None, None
            else:
                train_metrics, val_metrics, train_data, val_data = compiled.train_validate(
                    {input_pop: epoch_x}, {output_pop: train_y},
                    validation_x={input_pop: val_x}, validation_y={output_pop: val_y},
                    num_epochs=1, start_epoch=epoch, shuffle=True, callbacks=callbacks,
                    validation_callbacks=spike_recorders(hidden_layers, held_out, len(val_x)))

            train = train_metrics[output_pop]

            # mlGeNN records the loss at the first backward step, which a readout window
            # that ends at the trial end skips, so it stays 0 there: leave it empty
            train_loss = (float(np.mean(train_data["loss"])) if args.readout_start_ms is None
                          else float("nan"))
            # inf only means a softmax probability of the true class underflowed to 0 in the
            # recorded -log(p); the gradient uses p itself and stays finite
            if np.isnan(train_loss) and args.readout_start_ms is None:
                raise FloatingPointError(f"Training loss is nan in epoch {epoch}")
            val_correct = val_total = ""
            if val_metrics is not None:
                val_correct = val_metrics[output_pop].correct
                val_total = val_metrics[output_pop].total
            test = {}
            if args.test_every_epoch:
                test = dict(test_correct=val_correct, test_total=val_total)
                val_correct = val_total = ""
            metrics_log.write(epoch=epoch, train_correct=train.correct, train_total=train.total,
                              train_loss="" if np.isnan(train_loss) else train_loss,
                              val_correct=val_correct,
                              val_total=val_total, seconds=round(perf_counter() - start, 1),
                              lr=epoch_lr, **test)
            score = None
            if args.lr_schedule == "plateau":
                score = (val_correct / val_total if args.plateau_monitor == "validation"
                         else -train_loss)
            cut = lr.end_epoch(epoch, score)
            log_spike_counts(spikes_log, epoch, "train", train_data, hidden_layers)
            if trace:
                log_lambda_trace(lambda_log, epoch, train_data, limit_recorder.limits,
                                 hidden_layers)
            if val_data is not None:
                log_spike_counts(spikes_log, epoch, held_out, val_data, hidden_layers)
            validation = f", validation {val_correct}/{val_total}" if val_total else ""
            if test:
                validation = f", test {test['test_correct']}/{test['test_total']}"
            print(f"Epoch {epoch}: train {train.correct}/{train.total}{validation}, "
                  f"train loss {train_loss:.4f}{kept}{cut}")
            if limit_logger.blocked:
                raise RuntimeError(f"LambdavLimit of {', '.join(limit_logger.blocked)} is 0 after "
                                   f"epoch {epoch}: no loss gradient passes through it any more")


if __name__ == "__main__":
    main()
