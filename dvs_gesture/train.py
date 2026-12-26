"""Train the conv SNN on DVS Gesture with EventProp. Usually started by run.py.

    python train.py DATA_DIR RUN_DIR --config configs/best.json [--run NAME] [options]

Options given on the command line override the config.
"""
import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from ml_genn.callbacks import Callback, Checkpoint, OptimiserParamSchedule, SpikeRecorder
from ml_genn.serialisers import Numpy
from ml_genn.utils.data import calc_max_spikes

from data import (ENCODINGS, EVDOWNSAMPLING_PARAMS, RESULTS_DIR, VALIDATION_SUBJECTS,
                  augment_spikes, augmentation_growth, encode_recordings, load_dataset,
                  max_spikes_per_neuron, split_train_validation)
from model import (CHANNELS, HIDDEN_SIZE, LAYERS, SPIKING_WEIGHT_SD, SYNAPSES, TAU_MEM_MS,
                   TAU_SYN_MS, build_network, compile_for_training, load_weights)
from replay_initial import apply_reference, find_reference, verify_start

ACTIVITY_FIELDS = ["epoch", "split", "layer", "mean_per_neuron", "max_per_neuron",
                   "silent_fraction", "sd_across_neurons", "p5_per_neuron", "p50_per_neuron",
                   "p95_per_neuron"]


def load_config(path, run=None):
    """Settings of a config file: those of its "base" config, its own, then those of the run."""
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
        # A store_true flag consumes no CLI arguments. Its JSON setting
        # supplies a boolean default directly, including an explicit false.
        if action.nargs == 0:
            if not isinstance(value, bool):
                parser.error(f"Config setting {key!r} requires JSON true or false")
            continue
        values = value if isinstance(value, list) else [value]
        if isinstance(action.nargs, int) and len(values) != action.nargs:
            parser.error(f"Config setting {key!r} needs {action.nargs} values")
        if action.choices is not None and any(v not in action.choices for v in values):
            parser.error(f"Config setting {key!r} must be one of {list(action.choices)}")
    parser.set_defaults(**config)


def lr_factor(epoch, epochs, warmup_epochs, schedule):
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    if schedule == "cosine":
        return 0.5 * (1.0 + np.cos(np.pi * (epoch - warmup_epochs) / (epochs - warmup_epochs)))
    return 1.0


def lr_callback(epochs, warmup_epochs, schedule):
    # scales every optimiser by the change of the factor since the last epoch, so frozen
    # layers (lr 0) stay frozen
    def scale(epoch, alpha):
        previous = lr_factor(epoch - 1, epochs, warmup_epochs, schedule) if epoch > 0 else 1.0
        return alpha * lr_factor(epoch, epochs, warmup_epochs, schedule) / previous
    return OptimiserParamSchedule("alpha", scale)


def activity_stats(counts):
    counts = np.asarray(counts)  # (recordings, neurons)
    per_neuron = counts.mean(axis=0)
    p5, p50, p95 = np.percentile(per_neuron, (5, 50, 95))
    return dict(mean_per_neuron=per_neuron.mean(), max_per_neuron=int(counts.max()),
                silent_fraction=np.mean(counts.sum(axis=0) == 0),
                sd_across_neurons=per_neuron.std(), p5_per_neuron=p5, p50_per_neuron=p50,
                p95_per_neuron=p95)


def spike_recorders(layers, split, num_examples):
    # the filter leaves out the padding of the last batch
    return [SpikeRecorder(layer, key=(split, layer.name), record_counts=True,
                          example_filter=np.arange(num_examples))
            for layer in layers]


class ValidationLogits(Callback):
    """Capture the original loop's last validation pass for the reload comparison."""
    def __init__(self, output, labels):
        self.output = output
        self.labels = labels

    def create_state(self, compiled_network, **kwargs):
        return compiled_network, []

    def on_batch_end(self, state, batch, metrics):
        net, batches = state
        batches.append(net.get_readout(self.output).copy())

    def on_epoch_end(self, state, epoch, metrics):
        logits = np.concatenate(state[1])[:len(self.labels)]
        np.savez("validation_last.npz", logits=logits, labels=self.labels, epoch=epoch)


class CSVLog:
    def __init__(self, filename, fieldnames):
        self.filename = filename
        self.fieldnames = fieldnames
        with open(filename, "w", newline="") as f:
            csv.DictWriter(f, fieldnames).writeheader()

    def write(self, **row):
        with open(self.filename, "a", newline="") as f:
            csv.DictWriter(f, self.fieldnames).writerow(row)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run", help="run of the config")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--seed", type=int, default=1)

    data = parser.add_argument_group("data")
    data.add_argument("--encoding", choices=ENCODINGS, default="evdownsampling")
    data.add_argument("--crop-ms", type=int, help="keep the first N ms of each recording")
    data.add_argument("--evd-tau-theta-ms", type=float, default=EVDOWNSAMPLING_PARAMS[0])
    data.add_argument("--evd-tau-accumulator-ms", type=float, default=EVDOWNSAMPLING_PARAMS[1])
    data.add_argument("--evd-beta", type=float, default=EVDOWNSAMPLING_PARAMS[2])
    data.add_argument("--val-subjects", type=int, nargs="+", default=list(VALIDATION_SUBJECTS))
    data.add_argument("--train-all", action="store_true",
                      help="train on all training subjects, no validation")
    data.add_argument("--test-every-epoch", action="store_true",
                      help="with --train-all: score the test set after every epoch, as Arfa "
                           "et al. did (for comparison only, never to choose settings)")
    data.add_argument("--aug-shift-px", type=float, default=0.0)
    data.add_argument("--aug-zoom", type=float, nargs=2, default=(1.0, 1.0),
                      metavar=("LOW", "HIGH"))
    data.add_argument("--aug-rotate-deg", type=float, default=0.0)

    network = parser.add_argument_group("network")
    network.add_argument("--channels", type=int, nargs=3, default=CHANNELS,
                         metavar=("CONV1", "CONV2", "CONV3"))
    network.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    network.add_argument("--tau-mem-ms", type=float, default=TAU_MEM_MS)
    network.add_argument("--tau-syn-ms", type=float, default=TAU_SYN_MS)
    network.add_argument("--synapse", choices=SYNAPSES, default="exponential")
    network.add_argument("--subtract-reset", action="store_true",
                         help="subtract the threshold at a spike instead of resetting to 0")
    network.add_argument("--spiking-weight-sd", type=float, default=SPIKING_WEIGHT_SD)

    training = parser.add_argument_group("training")
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--batch-size", type=int, default=16)
    training.add_argument("--lr", type=float, default=0.012)
    training.add_argument("--lr-schedule", choices=("constant", "cosine"), default="cosine")
    training.add_argument("--warmup-epochs", type=int, default=5)
    training.add_argument("--grad-limit", type=float, default=200.0,
                          help="EventProp's limit on the adjoint jumps")
    training.add_argument("--max-spikes", type=int, default=8000,
                          help="spikes per neuron and trial the EventProp buffers hold")
    training.add_argument("--same-batch", action="store_true",
                          help="replay every batch before the next forward pass")
    training.add_argument("--local-windows", type=int, default=0,
                          help="number of temporal training windows, 0 to disable")
    training.add_argument("--local-weight", type=float, default=0.0,
                          help="weight of mean window cross-entropy in addition to gesture CE")
    training.add_argument("--aux-weight", type=float, default=0.0,
                          help="weight of mean CE of training-only conv2 and conv3 heads")
    training.add_argument("--reg-target", type=float, default=100.0,
                          help="spikes per neuron and trial")
    training.add_argument("--reg-strength", type=float, nargs=2, default=(5e-9, 5e-9),
                          metavar=("BELOW", "ABOVE"))
    training.add_argument("--reg-strength-conv", type=float, nargs=2,
                          metavar=("BELOW", "ABOVE"), help="for conv1-3 (default: --reg-strength)")
    training.add_argument("--freeze", nargs="*", choices=LAYERS, default=[],
                          help="layers whose input weights are not trained")
    training.add_argument("--initial-reference", type=Path,
                          help="reuse only the untrained stock weights of a replay snapshot")
    training.add_argument("--init-run", type=Path,
                          help="start --init-layers from the last weights of this run (a folder, "
                               "or its name in the results folder)")
    training.add_argument("--init-layers", nargs="+", choices=LAYERS + ("output",),
                          default=["conv1", "conv2", "conv3"])

    known, _ = parser.parse_known_args(argv)
    if known.config is not None:
        try:
            apply_config(parser, load_config(known.config, known.run))
        except ValueError as error:
            parser.error(str(error))
    elif known.run is not None:
        parser.error("--run needs --config")
    args = parser.parse_args(argv)

    if args.seed == 0:
        parser.error("--seed 0 makes GeNN pick a random seed")
    if not 0 <= args.warmup_epochs < args.epochs:
        parser.error("--warmup-epochs must be in [0, --epochs)")
    if args.test_every_epoch and not args.train_all:
        parser.error("--test-every-epoch needs --train-all")
    if not all(np.isfinite(v) and v >= 0 for v in (args.local_weight, args.aux_weight)):
        parser.error("Loss weights must be finite and nonnegative")
    if not ((args.local_windows == 0 and args.local_weight == 0) or
            (2 <= args.local_windows <= 16 and args.local_weight > 0)):
        parser.error("Use 2 to 16 --local-windows with positive --local-weight, or zero for both")
    if (args.local_weight or args.aux_weight) and not args.same_batch:
        parser.error("Training-only losses need --same-batch")
    if args.same_batch:
        if args.test_every_epoch or args.freeze or args.init_run is not None:
            parser.error("--same-batch trains from scratch without freezing or test monitoring")
        if args.batch_size < 2 or not float(args.reg_target).is_integer() or args.reg_target < 0:
            parser.error("--same-batch needs batch size >= 2 and a nonnegative integer spike target")
    args.aug_zoom = tuple(args.aug_zoom)
    if (args.aug_shift_px < 0 or args.aug_rotate_deg < 0
            or not 0 < args.aug_zoom[0] <= args.aug_zoom[1]):
        parser.error("--aug-shift-px and --aug-rotate-deg must be >= 0, "
                     "--aug-zoom needs 0 < LOW <= HIGH")
    args.channels = tuple(args.channels)
    args.reg_strength = tuple(args.reg_strength)
    if args.reg_strength_conv is not None:
        args.reg_strength_conv = tuple(args.reg_strength_conv)
    if args.initial_reference is not None:
        if args.init_run or args.freeze or args.train_all or args.test_every_epoch:
            parser.error("--initial-reference requires validation from scratch without freezing")
        try:
            args.initial_reference, args.initial_sha256 = find_reference(
                args.initial_reference.resolve(), args)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
    if args.init_run is not None:
        args.init_run = (RESULTS_DIR / args.init_run).resolve()
        other = json.loads((args.init_run / "run_config.json").read_text())
        for name in ("channels", "hidden_size", "val_subjects"):
            if list(np.atleast_1d(other[name])) != list(np.atleast_1d(getattr(args, name))):
                parser.error(f"--init-run has another {name}: {other[name]}")
        if other["train_all"] or args.train_all:
            parser.error("--init-run needs runs with a validation split")
        args.init_epoch = other["epochs"] - 1
    return args


def main():
    args = parse_args()
    np.random.seed(args.seed)
    if args.config:
        print(f"Config: {args.config.resolve()}" + (f", run {args.run}" if args.run else ""))

    cache_dir = args.cache_dir.resolve() if args.cache_dir else None
    evd_params = (args.evd_tau_theta_ms, args.evd_tau_accumulator_ms, args.evd_beta)
    encoding = dict(encoding=args.encoding, cache_dir=cache_dir, crop_ms=args.crop_ms,
                    evd_params=evd_params)
    dataset = load_dataset(args.data_root.resolve(), train=True)
    train_idx, val_idx = split_train_validation(dataset, args.val_subjects)
    train_x, train_y, train_len = encode_recordings(dataset, train_idx,
                                                    description="Encoding training", **encoding)
    val_x, val_y, val_len = encode_recordings(dataset, val_idx,
                                              description="Encoding validation", **encoding)
    test_len = np.zeros(1, dtype=int)
    if args.test_every_epoch:
        test_set = load_dataset(args.data_root.resolve(), train=False)
        test_x, test_y, test_len = encode_recordings(test_set, list(range(len(test_set))),
                                                     description="Encoding test", **encoding)

    example_timesteps = int(max(train_len.max(), val_len.max(), test_len.max()))
    if args.train_all:
        train_x = train_x + val_x
        train_y = np.concatenate((train_y, val_y))
        train_len = np.concatenate((train_len, val_len))
        val_x, val_y = [], val_y[:0]
        if args.test_every_epoch:
            # the test set takes the place of the validation recordings
            val_x, val_y = test_x, test_y
    held_out = "test" if args.test_every_epoch else "validation"

    augment = args.aug_shift_px > 0 or args.aug_rotate_deg > 0 or args.aug_zoom != (1.0, 1.0)
    growth = augmentation_growth(args.aug_zoom, args.aug_rotate_deg) if augment else 1
    input_buffer = args.batch_size * calc_max_spikes(train_x + val_x) * growth
    peak_input = max_spikes_per_neuron(train_x + val_x)
    # the spike buffer of a neuron holds the trial being read backwards and the next one
    if 2 * peak_input + 2 > args.max_spikes:
        raise ValueError(f"An input neuron fires {peak_input} times; "
                         f"--max-spikes must be at least {2 * peak_input + 2}")
    if args.test_every_epoch:
        print(f"Train: {len(train_x)}, test after every epoch: {len(val_x)}")
    else:
        print(f"Train: {len(train_x)}, validation: {len(val_x)} "
              f"(subjects {', '.join(map(str, args.val_subjects))})")
    print(f"Encoding: {args.encoding}, trial: {example_timesteps} ms")

    if (args.run_dir / "metrics.csv").exists():
        raise SystemExit(f"{args.run_dir} already holds a run")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(args.run_dir)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(example_timesteps=example_timesteps, input_buffer=input_buffer,
                    evd_params=evd_params, cache_dir=str(cache_dir) if cache_dir else None)
    Path("run_config.json").write_text(json.dumps(settings, indent=2))

    network = build_network(input_buffer, args.channels, args.hidden_size, args.tau_mem_ms,
                            args.tau_syn_ms, args.synapse, args.subtract_reset,
                            args.spiking_weight_sd)
    if args.init_run is not None:
        load_weights(network, args.init_run / "checkpoints", args.init_epoch, args.init_layers)
        print(f"{', '.join(args.init_layers)} start from {args.init_run.name}, "
              f"epoch {args.init_epoch}")
    input_pop, output_pop = network.populations[0], network.populations[-1]
    spiking = network.populations[1:-1]
    if args.same_batch:
        from same_batch import SameBatchTrainer, prepare_network
        heads = prepare_network(network, spiking, output_pop, args)
    compiled = compile_for_training(
        network, example_timesteps, learning_rate=args.lr, batch_size=args.batch_size,
        max_spikes=args.max_spikes, grad_limit=args.grad_limit, reg_strength=args.reg_strength,
        reg_target=args.reg_target, conv_reg_strength=args.reg_strength_conv, seed=args.seed,
        frozen=args.freeze, record_loss=not args.same_batch)

    metrics_log = CSVLog("metrics.csv", ["epoch", "train_correct", "train_total", "train_loss",
                                         "val_correct", "val_total", "seconds", "lr"]
                         + (["updates", "val_loss", "local_ce", "auxiliary_ce", "objective"]
                            if args.same_batch else ["backward_batches"])
                         + (["test_correct", "test_total"] if args.test_every_epoch else []))
    spikes_log = CSVLog("spikes.csv", ACTIVITY_FIELDS)
    checkpoint = Checkpoint(Numpy("checkpoints"))
    schedule = lr_callback(args.epochs, args.warmup_epochs, args.lr_schedule)
    augment_rng = np.random.default_rng(args.seed)

    with compiled:
        if args.initial_reference is not None:
            apply_reference(compiled, args.initial_reference)
        compiled.save(("initial",), Numpy("checkpoints"))
        if args.initial_reference is not None:
            verify_start(args.initial_sha256, args.aux_weight)
            # Start shuffling from the same seed regardless of graph construction.
            np.random.seed(args.seed)
        if args.same_batch:
            trainer = SameBatchTrainer(compiled, input_pop, spiking, heads, args)
        for epoch in range(args.epochs):
            start = perf_counter()
            epoch_x = train_x
            if augment:
                epoch_x = augment_spikes(train_x, augment_rng, args.aug_shift_px, args.aug_zoom,
                                         args.aug_rotate_deg)
                if args.batch_size * calc_max_spikes(epoch_x) > input_buffer:
                    raise ValueError(f"Augmented input needs more than {input_buffer} spikes")
            lr = args.lr * lr_factor(epoch, args.epochs, args.warmup_epochs, args.lr_schedule)
            extra = {}
            if args.same_batch:
                train, train_data, val, val_data, extra = trainer.epoch(
                    epoch, lr, epoch_x, train_y, train_len, val_x, val_y)
                compiled.save((epoch,), Numpy("checkpoints"))
                train_loss = train.loss / train.total
            else:
                callbacks = ["batch_progress_bar", checkpoint, schedule,
                             *spike_recorders(spiking, "train", len(train_x))]
                if len(val_x):
                    val_callbacks = spike_recorders(spiking, held_out, len(val_x))
                    if epoch == args.epochs - 1 and not args.test_every_epoch:
                        val_callbacks.append(ValidationLogits(output_pop, val_y))
                    train_metrics, val_metrics, train_data, val_data = compiled.train_validate(
                        {input_pop: epoch_x}, {output_pop: train_y},
                        validation_x={input_pop: val_x}, validation_y={output_pop: val_y},
                        num_epochs=1, start_epoch=epoch, shuffle=True, callbacks=callbacks,
                        validation_callbacks=val_callbacks)
                    val = val_metrics[output_pop]
                else:
                    train_metrics, train_data = compiled.train(
                        {input_pop: epoch_x}, {output_pop: train_y},
                        num_epochs=1, start_epoch=epoch, shuffle=True, callbacks=callbacks)
                    val, val_data = None, None
                train = train_metrics[output_pop]
                # Legacy mlGeNN records a delayed loss which can underflow.
                train_loss = float(np.mean(train_data["loss"]))
                extra["backward_batches"] = len(train_data["loss"])
            if np.isnan(train_loss):
                raise FloatingPointError(f"Training loss is nan in epoch {epoch}")
            row = dict(epoch=epoch, train_correct=train.correct, train_total=train.total,
                       train_loss=train_loss, seconds=round(perf_counter() - start, 1),
                       lr=lr, **extra)
            held_out_score = ""
            if val is not None:
                correct, total = val.correct, val.total
                prefix = "test" if args.test_every_epoch else "val"
                row.update({f"{prefix}_correct": correct, f"{prefix}_total": total})
                held_out_score = f", {held_out} {correct}/{total}"
            metrics_log.write(**row)
            for split, data in (("train", train_data), (held_out, val_data)):
                if data is not None:
                    for layer in spiking:
                        spikes_log.write(epoch=epoch, split=split, layer=layer.name,
                                         **activity_stats(data[(split, layer.name)]))
            print(f"Epoch {epoch}: train {train.correct}/{train.total}{held_out_score}, "
                  f"train loss {train_loss:.4f}")


if __name__ == "__main__":
    main()
