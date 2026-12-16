"""Check mlGeNN's EventProp gradients against finite differences of the loss.

    python gradient_check.py RUN_DIR [--epoch 99] [--batches 8]

Takes a checkpoint of a validation-split run and a fixed set of its training recordings (no
augmentation, no regulariser). It gets the EventProp gradient of the cross-entropy loss twice,
once with the run's --grad-limit clipping of the adjoint jumps and once without, then measures
the slope of the loss with central differences along a few directions per layer:

  gradient   along the EventProp gradient itself: finite difference / EventProp should be 1
  half       the gradient on a random half of the weights: same, on a different direction
  random     random directions: EventProp predicts a slope near 0

Each layer is perturbed on its own, at three step sizes. Results go to a new folder in the
results directory (gradient_check.csv, summary.txt, and the gradients in gradients.npz for
sg_gradient_check.py). Nothing in RUN_DIR is changed.
"""
import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from ml_genn.callbacks import Callback
from ml_genn.serialisers import Numpy

from data import (COUNT_LEVELS, DATA_DIR, EVDOWNSAMPLING_PARAMS, RESULTS_DIR,
                  VALIDATION_SUBJECTS, encode_recordings, input_channels, load_dataset,
                  split_train_validation)
from model import (CHANNELS, HIDDEN_SIZE, TAU_MEM_MS, TAU_SYN_MS, build_network,
                   compile_for_training)
from plots import train_dir

NO_CLIP = 1e20


class BatchLoss(Callback):
    """Mean cross-entropy of each batch, computed from the readout in float64."""

    def __init__(self, output_pop, labels, batch_size):
        self.output_pop = output_pop
        self.labels = labels
        self.batch_size = batch_size
        self.losses = []

    def create_state(self, compiled_network, **kwargs):
        return compiled_network

    def on_batch_end(self, compiled, batch, metrics):
        y = self.labels[batch * self.batch_size:(batch + 1) * self.batch_size]
        if len(y) == 0:
            return
        readout = compiled.get_readout(self.output_pop)[:len(y)].astype(np.float64)
        z = readout - readout.max(axis=1, keepdims=True)
        log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        self.losses.append(-log_p[np.arange(len(y)), y].mean())


class Gradients(Callback):
    """Sums the batch-reduced weight gradients. At the end of batch b they belong to b - 1."""

    def __init__(self, updates, batches):
        self.updates = updates
        self.batches = batches
        self.sums = {}

    def create_state(self, compiled_network, **kwargs):
        return compiled_network

    def on_batch_end(self, compiled, batch, metrics):
        if not 0 < batch <= self.batches:
            return
        for name, update in self.updates.items():
            var = update.vars["ReducedGradient"]
            var.pull_from_device()
            g = np.array(var.view, dtype=np.float64).ravel()
            self.sums[name] = self.sums.get(name, 0) + g


def gradient_updates(compiled, connections):
    # mlGeNN names them CUBatchReduceWeight<i>; match them to connections by synapse group
    by_group = {compiled.connection_populations[c].name: c.name for c in connections}
    updates = {}
    for name, update in compiled.genn_model.custom_updates.items():
        if name.startswith("CUBatchReduceWeight"):
            updates[by_group[update.synapse_group.name]] = update
    if sorted(updates) != sorted(c.name for c in connections):
        raise RuntimeError(f"Found gradients for {sorted(updates)} only")
    return updates


def get_weights(compiled, connection):
    var = compiled.connection_populations[connection].vars["weight"]
    var.pull_from_device()
    return np.array(var.view, dtype=np.float64).ravel()


def set_weights(compiled, connection, w):
    var = compiled.connection_populations[connection].vars["weight"]
    var.view[:] = w.reshape(var.view.shape)
    var.push_to_device()


def mean_loss(compiled, x, y, batch_size, input_pop, output_pop):
    loss = BatchLoss(output_pop, y, batch_size)
    compiled.train({input_pop: x}, {output_pop: y}, num_epochs=1, shuffle=False,
                   callbacks=[loss])
    return float(np.mean(loss.losses))


def gradient(compiled, x, y, batch_size, input_pop, output_pop, connections):
    """Gradient of the mean loss over x, and that loss. Runs twice: the first pass only sets
    the adjoint limits from this data (they start at 1)."""
    batches = len(x) // batch_size
    # one extra batch, during which the backward pass of the last real batch runs
    x_pass, y_pass = x + x[:batch_size], np.concatenate((y, y[:batch_size]))
    updates = gradient_updates(compiled, connections)
    for _ in range(2):
        grads = Gradients(updates, batches)
        loss = BatchLoss(output_pop, y, batch_size)
        _, data = compiled.train({input_pop: x_pass}, {output_pop: y_pass}, num_epochs=1,
                                 shuffle=False, callbacks=[grads, loss])
    recorded = float(np.mean(data["loss"][:batches]))
    return ({k: v / batches for k, v in grads.sums.items()},
            float(np.mean(loss.losses[:batches])), recorded)


def directions(g, num, rng):
    """Unit directions: the gradient, the gradient on random halves, random."""
    out = [("gradient", g / np.linalg.norm(g))]
    for k in range(num):
        half = g * (rng.random(g.size) < 0.5)
        out.append((f"half{k + 1}", half / np.linalg.norm(half)))
    for k in range(num):
        r = rng.standard_normal(g.size)
        out.append((f"random{k + 1}", r / np.linalg.norm(r)))
    return out


def fit(fd, ep):
    fd, ep = np.asarray(fd), np.asarray(ep)
    r = np.corrcoef(fd, ep)[0, 1]
    slope = np.sum(fd * ep) / np.sum(ep * ep)
    return r, slope


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--epoch", default=None, help="checkpoint (default: the last epoch)")
    parser.add_argument("--batches", type=int, default=8, help="training batches to use")
    parser.add_argument("--directions", type=int, default=4,
                        help="half and random directions per layer (each)")
    parser.add_argument("--steps", type=float, nargs="+", default=[0.003, 0.01, 0.03],
                        help="step sizes, relative to the norm of the layer's weights")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = train_dir(args.run_dir)
    config = json.loads((run_dir / "run_config.json").read_text())
    if config.get("train_all"):
        parser.error("Use a run with a validation split; it never saw these subjects' data")
    if config.get("delay_layers") or config.get("tau_layers") or config.get("recurrent_weight_sd"):
        parser.error("Only plain runs (no delays, learned tau or recurrence) are supported")
    epoch = args.epoch if args.epoch is not None else str(config["epochs"] - 1)
    batch_size = config["batch_size"]
    if batch_size < 2:
        parser.error("Needs batch size >= 2 (mlGeNN only reduces gradients across a batch)")

    dataset = load_dataset(args.data.resolve(), train=True)
    train_idx, _ = split_train_validation(dataset, config.get("val_subjects",
                                                              VALIDATION_SUBJECTS))
    cache_dir = Path(config["cache_dir"]) if config.get("cache_dir") else None
    # same call as train.py, so the cached encoding is reused
    train_x, train_y, _ = encode_recordings(
        dataset, train_idx, config["encoding"], "Encoding training", config.get("trial_ms"),
        cache_dir, config.get("crop_ms"), config.get("evd_params", EVDOWNSAMPLING_PARAMS),
        config.get("count_levels", COUNT_LEVELS))
    rng = np.random.default_rng(args.seed)
    chosen = rng.permutation(len(train_x))[:args.batches * batch_size]
    x = [train_x[i] for i in chosen]
    y = np.asarray(train_y)[chosen]

    network = build_network(config["input_buffer"],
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
                            adapt_beta=config.get("adapt_beta", 0.0),
                            adapt_tau_ms=config.get("adapt_tau_ms", 500.0),
                            hidden_size=config.get("hidden_size", HIDDEN_SIZE))
    key = int(epoch) if epoch.isdigit() else epoch
    network.load((key,), Numpy(str(run_dir / "checkpoints")))
    input_pop, output_pop = network.populations[0], network.populations[-1]
    connections = list(network.connections)
    names = [c.name for c in connections]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.results.resolve() / f"gradient_check_{stamp}_{run_dir.name}_epoch{epoch}"
    out.mkdir(parents=True)
    summary = open(out / "summary.txt", "w")

    def report(line=""):
        print(line, flush=True)
        summary.write(line + "\n")

    report(f"Run: {run_dir}\nCheckpoint: epoch {epoch}\n{len(x)} training recordings "
           f"({args.batches} batches of {batch_size}), seed {args.seed}, no regulariser\n"
           f"Steps: {args.steps} x the norm of each layer's weights")

    def compile_model(grad_limit, folder):
        (out / folder).mkdir()
        os.chdir(out / folder)
        return compile_for_training(network, config["example_timesteps"], grad_limit,
                                    (0.0, 0.0), config["reg_target"], config["seed"],
                                    learning_rate=0.0, batch_size=batch_size,
                                    max_spikes=config["max_spikes"])

    args_common = (x, y, batch_size, input_pop, output_pop)
    rows = []
    compiled = compile_model(NO_CLIP, "no_clip")
    with compiled:
        g, loss0, recorded = gradient(compiled, *args_common, connections)
        report(f"Loss: {loss0:.6f} (mlGeNN's own record: {recorded:.6f})")
        dir_rng = np.random.default_rng(args.seed + 1)
        dirs = {n: directions(g[n], args.directions, dir_rng) for n in names}
        total = len(names) * len(dirs[names[0]]) * len(args.steps) * 2
        done = 0
        for c in connections:
            w0 = get_weights(compiled, c)
            norm = np.linalg.norm(w0)
            for label, d in dirs[c.name]:
                for step in args.steps:
                    eps = step * norm
                    losses = []
                    for sign in (1, -1):
                        set_weights(compiled, c, w0 + sign * eps * d)
                        losses.append(mean_loss(compiled, *args_common))
                        done += 1
                    rows.append(dict(layer=c.name, direction=label, step=step, eps=eps,
                                     loss_plus=losses[0], loss_minus=losses[1],
                                     fd=(losses[0] - losses[1]) / (2 * eps),
                                     ep=float(g[c.name] @ d), d=d))
                print(f"  {c.name} {label}: {done}/{total} loss evaluations", flush=True)
            set_weights(compiled, c, w0)

    compiled = compile_model(config["grad_limit"], "clip")
    with compiled:
        g_clip, _, _ = gradient(compiled, *args_common, connections)
    for row in rows:
        row["ep_clip"] = float(g_clip[row["layer"]] @ row.pop("d"))
    # for sg_gradient_check.py: in mlGeNN's order, as the checkpoints keep the weights
    np.savez(out / "gradients.npz", chosen=chosen, loss=loss0,
             **{f"{n}_no_clip": g[n] for n in names}, **{f"{n}_clip": g_clip[n] for n in names})

    with open(out / "gradient_check.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report(f"\nGradient norms, and clipping at grad_limit {config['grad_limit']}:")
    report(f"  {'layer':<8}{'|g|':>11}{'|g clip|':>11}{'cos':>8}")
    for n in names:
        cos = g[n] @ g_clip[n] / (np.linalg.norm(g[n]) * np.linalg.norm(g_clip[n]))
        report(f"  {n:<8}{np.linalg.norm(g[n]):11.3e}{np.linalg.norm(g_clip[n]):11.3e}"
               f"{cos:8.3f}")

    report("\nFinite difference / EventProp along the EventProp gradient (1 = correct):")
    report(f"  {'layer':<8}" + "".join(f"{f'step {s}':>13}" for s in args.steps))
    for n in names:
        ratios = [r["fd"] / r["ep"] for r in rows
                  if r["layer"] == n and r["direction"] == "gradient"]
        report(f"  {n:<8}" + "".join(f"{v:13.3f}" for v in ratios))

    report("\nAll directions: correlation r and fitted slope of finite difference against "
           "EventProp (1 and 1 = correct)")
    for target, label in (("ep", "no clip"), ("ep_clip", "clip")):
        report(f"  {label}:")
        for n in names:
            parts = []
            for s in args.steps:
                sel = [r for r in rows if r["layer"] == n and r["step"] == s]
                r_val, slope = fit([r["fd"] for r in sel], [r[target] for r in sel])
                parts.append(f"r {r_val:6.3f} slope {slope:6.3f}")
            report(f"    {n:<8}" + "   ".join(parts))

    report("\nRandom directions, mean |slope| (EventProp predicts the second number):")
    for n in names:
        parts = []
        for s in args.steps:
            sel = [r for r in rows if r["layer"] == n and r["step"] == s
                   and r["direction"].startswith("random")]
            parts.append(f"{np.mean([abs(r['fd']) for r in sel]):.2e} vs "
                         f"{np.mean([abs(r['ep']) for r in sel]):.2e}")
        report(f"  {n:<8}" + "   ".join(parts))
    report(f"\nResults in {out}")
    summary.close()


if __name__ == "__main__":
    main()
