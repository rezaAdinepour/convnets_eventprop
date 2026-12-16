"""The same network as an EventProp run, trained with surrogate gradients (PyTorch) instead.

    python surrogate.py RUN_DIR [RUN_DIR ...] --check                          # no training
    python surrogate.py RUN_DIR [RUN_DIR ...] --epochs 2 --warmup-epochs 1     # smoke test
    python surrogate.py RUN_DIR [RUN_DIR ...]

Needs PyTorch but not mlGeNN, so it runs in another environment than train.py. Each RUN_DIR is a
finished EventProp run. Its fold, encoded input, start weights, augmentation (the same random
draws), neuron model, readout, loss, lr schedule and batch size are used again, and the forward pass
follows the time steps of GeNN. What differs:

  gradient      surrogate (fast sigmoid) through time instead of EventProp. As in snnTorch the
                reset is not differentiated. No gradient limit.
  regulariser   none (EventProp adds its spike count term to the adjoint, which has no
                counterpart here)
  batch order   other random numbers

--check loads the final EventProp weights and compares the validation accuracy here with the logged
one (it should agree within a recording or two), and compares the hand-written backward pass
with PyTorch's autograd.

--keep-conv fixes conv1-3 at the final EventProp weights and trains only hidden and output. The
other way round, conv layers from here and the rest by EventProp, is configs/layers.json.

The run folders have the layout of train.py: plots.py and ensemble.py work on them, in the
environment of train.py.
"""
import argparse
import csv
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from time import perf_counter

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = Path(os.environ.get("DVS_GESTURE_RESULTS", ROOT / "results"))

# as in data.py and model.py, which need mlGeNN to import
WIDTH, BORDER, POLARITIES = 34, 1, 2
PIXELS = WIDTH * WIDTH * POLARITIES
NUM_CLASSES = 11
TAU_OUT_MS = 20.0
SLOPE = 9.7  # surrogate slope of Arfa et al.
LAST_TRAINING_SUBJECT = 23

LAYERS = ("conv1", "conv2", "conv3", "hidden", "output")
SPIKING = LAYERS[:-1]
CONV = LAYERS[:3]
METRICS = ["epoch", "train_correct", "train_total", "train_loss", "val_correct", "val_total",
           "seconds", "lr"]
ACTIVITY = ["epoch", "split", "layer", "mean_per_neuron", "max_per_neuron", "silent_fraction",
            "sd_across_neurons", "p5_per_neuron", "p50_per_neuron", "p95_per_neuron"]


class LIF(torch.autograd.Function):
    """LIF neurons with exponential synapses over a whole trial, (time steps, neurons).

    i[t] = a i[t-1] + x[t-1],  u[t] = b v[t-1] + (1 - b) i[t],  spike if u >= 1, then v = 0.
    """

    @staticmethod
    def forward(ctx, x, a, b, slope):
        spikes = torch.zeros_like(x)
        surrogate = torch.empty(x.shape, dtype=torch.half, device=x.device)
        i, v = torch.zeros_like(x[0]), torch.zeros_like(x[0])
        inputs, outputs, voltages = x.unbind(0), spikes.unbind(0), surrogate.unbind(0)
        for t in range(len(inputs)):
            if t > 0:
                i.mul_(a).add_(inputs[t - 1])
            v.lerp_(i, 1.0 - b)
            fired = v >= 1.0
            outputs[t].copy_(fired)
            voltages[t].copy_(v)
            v.masked_fill_(fired, 0.0)
        surrogate.sub_(1.0).abs_().mul_(slope).add_(1.0).pow_(-2)
        ctx.save_for_backward(spikes, surrogate)
        ctx.constants = a, b
        return spikes

    @staticmethod
    def backward(ctx, grad):
        spikes, surrogate = ctx.saved_tensors
        a, b = ctx.constants
        out = torch.zeros_like(grad)
        grad_u, grad_i = torch.zeros_like(grad[0]), torch.zeros_like(grad[0])
        grads, fired = grad.unbind(0), spikes.unbind(0)
        slopes, outs = surrogate.unbind(0), out.unbind(0)
        for t in range(len(grads) - 1, 0, -1):
            # nothing passes a reset
            grad_u.mul_(b).addcmul_(grad_u, fired[t], value=-1.0)
            grad_u.add_(grads[t] * slopes[t])
            grad_i.mul_(a).add_(grad_u, alpha=1.0 - b)
            outs[t - 1].copy_(grad_i)
        return out, None, None, None


class Step(torch.autograd.Function):
    """One spike decision, only for the check against autograd."""

    @staticmethod
    def forward(ctx, u, slope):
        ctx.save_for_backward(u)
        ctx.slope = slope
        return (u >= 1.0).to(u.dtype)

    @staticmethod
    def backward(ctx, grad):
        u, = ctx.saved_tensors
        return grad / (1.0 + ctx.slope * (u - 1.0).abs()) ** 2, None


def readout_kernel(steps, a, b):
    """Effect of one hidden spike at every time step on the weighted mean of the output voltage."""
    weight = np.exp(-np.arange(steps) / steps) / steps
    kernel = np.zeros(steps)
    grad_v = grad_i = 0.0
    for t in range(steps - 1, 0, -1):
        grad_v = b * grad_v + weight[t]
        grad_i = a * grad_i + (1.0 - b) * grad_v
        kernel[t - 1] = grad_i
    return kernel


def sum_pool(x):
    """2x2 sums; an odd last row and column is left out, as in mlGeNN."""
    n, c, h, w = x.shape
    h, w = h // 2, w // 2
    return x[:, :, :2 * h, :2 * w].reshape(n, c, h, 2, w, 2).sum(dim=(3, 5))


class Network:
    def __init__(self, config, slope, device):
        self.steps = config["example_timesteps"]
        c1, c2, c3 = config["channels"]
        hidden = config["hidden_size"]
        # (kernel height, kernel width, in, out), as mlGeNN saves them
        self.shapes = {"conv1": (5, 5, POLARITIES, c1), "conv2": (3, 3, c1, c2),
                       "conv3": (3, 3, c2, c3), "hidden": (3, 3, c3, hidden),
                       "output": (hidden, NUM_CLASSES)}
        self.a = float(np.exp(-1.0 / config["tau_syn_ms"]))
        # synapses into conv1-3 (train.py --tau-syn-conv-ms; older runs have the one tau)
        self.a_conv = float(np.exp(-1.0 / (config.get("tau_syn_conv_ms") or config["tau_syn_ms"])))
        self.b = float(np.exp(-1.0 / config["tau_mem_ms"]))
        self.slope, self.device = slope, device
        self.kernel = torch.tensor(readout_kernel(self.steps, self.a, np.exp(-1.0 / TAU_OUT_MS)),
                                   dtype=torch.float32, device=device)
        self.weights = {}

    def load(self, checkpoints, epoch, layers=LAYERS, trainable=True):
        for name in layers:
            w = np.load(checkpoints / f"{epoch}-{name}-weight.npy").reshape(self.shapes[name])
            if name != "output":
                w = np.transpose(w, (3, 2, 0, 1))
            w = torch.tensor(np.ascontiguousarray(w), dtype=torch.float32, device=self.device)
            self.weights[name] = w.requires_grad_(trainable)

    def save(self, checkpoints, epoch):
        for name, w in self.weights.items():
            w = w.detach().cpu().numpy()
            if name != "output":
                w = np.transpose(w, (2, 3, 1, 0))
            np.save(checkpoints / f"{epoch}-{name}-weight.npy", np.ascontiguousarray(w).ravel())

    def __call__(self, x):
        """Readout (recordings, classes) and spike counts per layer (recordings, neurons)."""
        steps, batch = self.steps, len(x) // self.steps
        counts = {}

        def fire(name, current, a):
            spikes = LIF.apply(current.reshape(steps, -1), a, self.b, self.slope)
            counts[name] = spikes.detach().view(steps, batch, -1).sum(0).cpu().numpy()
            return spikes.view(current.shape)

        w = self.weights
        x = fire("conv1", F.conv2d(x, w["conv1"], stride=2), self.a_conv)
        x = fire("conv2", F.conv2d(x, w["conv2"], padding=1), self.a_conv)
        x = fire("conv3", F.conv2d(sum_pool(x), w["conv3"], padding=1), self.a_conv)
        x = fire("hidden", F.conv2d(sum_pool(x), w["hidden"]), self.a)
        # the output neurons do not spike, so their mean voltage is linear in the hidden spikes
        x = torch.einsum("t,tbn->bn", self.kernel, x.view(steps, batch, -1))
        return x @ w["output"], counts


def load_cache(path, steps):
    """Per recording the set bits of its (time step, input neuron) raster, and the labels."""
    with np.load(path) as cache:
        ends, labels, times = cache["end_spikes"], cache["labels"], cache["spike_times"]
        starts = np.concatenate(([0], np.cumsum(cache["spike_counts"])))
    if ends.shape[1] != PIXELS:
        raise SystemExit(f"{path} has {ends.shape[1]} input neurons, not {PIXELS}")
    rasters = []
    for end, start, stop in zip(ends, starts[:-1], starts[1:]):
        neuron = np.repeat(np.arange(PIXELS), np.diff(end, prepend=0))
        step = np.ceil(times[start:stop]).astype(np.int64)
        inside = step < steps
        rasters.append((step[inside] * PIXELS + neuron[inside]).astype(np.int32))
    return rasters, labels.astype(np.int64)


def draw_sources(config, rng, n):
    """Source neuron of every input neuron (-1: none) per recording; data.augment_spikes."""
    shift, zoom, rotate = (config["aug_shift_px"], config["aug_zoom"], config["aug_rotate_deg"])
    inner = WIDTH - 2 * BORDER
    centre = (inner - 1) / 2
    grid_y, grid_x = np.meshgrid(np.arange(inner), np.arange(inner), indexing="ij")
    dest = ((grid_y + BORDER) * WIDTH + grid_x + BORDER).ravel()
    u_base, v_base = (grid_x - centre).ravel(), (grid_y - centre).ravel()
    sources = np.full((n, PIXELS), -1)
    for source in sources:
        # the same calls in the same order as there, so the same augmented recordings
        dx, dy = rng.uniform(-shift, shift, 2)
        factor = rng.uniform(*zoom)
        angle = np.deg2rad(rng.uniform(-rotate, rotate))
        u, v = u_base - dx, v_base - dy
        x = np.rint((np.cos(angle) * u + np.sin(angle) * v) / factor + centre).astype(int)
        y = np.rint((-np.sin(angle) * u + np.cos(angle) * v) / factor + centre).astype(int)
        valid = (x >= 0) & (x < inner) & (y >= 0) & (y < inner)
        pixel = (y[valid] + BORDER) * WIDTH + x[valid] + BORDER
        for p in range(POLARITIES):
            source[dest[valid] * POLARITIES + p] = pixel * POLARITIES + p
    return sources


def make_input(rasters, sources, steps, device):
    """(time steps * recordings, polarity, height, width), time first."""
    x = torch.zeros((steps, len(rasters), PIXELS), dtype=torch.uint8, device=device)
    for b, raster in enumerate(rasters):
        one = torch.zeros(steps * PIXELS, dtype=torch.uint8, device=device)
        one[torch.from_numpy(raster.astype(np.int64)).to(device)] = 1
        one = one.view(steps, PIXELS)
        if sources is not None:
            source = torch.from_numpy(sources[b]).to(device)
            one = one[:, source.clamp(min=0)] * (source >= 0)
        x[:, b] = one
    x = x.view(-1, WIDTH, WIDTH, POLARITIES).permute(0, 3, 1, 2)
    return x.contiguous().float()


def activity_stats(counts):
    """As in train.py."""
    per_neuron = counts.mean(axis=0)
    p5, p50, p95 = np.percentile(per_neuron, (5, 50, 95))
    return dict(mean_per_neuron=per_neuron.mean(), max_per_neuron=int(counts.max()),
                silent_fraction=np.mean(counts.sum(axis=0) == 0),
                sd_across_neurons=per_neuron.std(), p5_per_neuron=p5, p50_per_neuron=p50,
                p95_per_neuron=p95)


def lr_factor(epoch, epochs, warmup):
    """Warm-up, then cosine; as in train.py."""
    if epoch < warmup:
        return (epoch + 1) / warmup
    return 0.5 * (1.0 + np.cos(np.pi * (epoch - warmup) / (epochs - warmup)))


def append_row(path, fields, row):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fields)
        if new:
            writer.writeheader()
        writer.writerow(row)


def predict(network, rasters, labels, batch_size):
    """Number of right predictions, and the spike counts."""
    correct, counts = 0, {name: [] for name in SPIKING}
    with torch.no_grad():
        for start in range(0, len(rasters), batch_size):
            part = slice(start, start + batch_size)
            readout, spikes = network(make_input(rasters[part], None, network.steps,
                                                 network.device))
            correct += int((readout.argmax(1).cpu().numpy() == labels[part]).sum())
            for name in SPIKING:
                counts[name].append(spikes[name])
    return correct, {name: np.concatenate(c) for name, c in counts.items()}


def load_reference(run_dir):
    """Config, encoded training and validation recordings of an EventProp run."""
    config = json.loads((run_dir / "run_config.json").read_text())
    expected = dict(train_all=False, encoding="evdownsampling", synapse="exponential",
                    subtract_reset=False, downsample="pool", hidden=True, lr_schedule="cosine",
                    readout="avg_var_exp_weight", readout_start_ms=None, recurrent_weight_sd=0.0,
                    adapt_beta=0.0, aug_window_ms=None, aug_blend=0.0, aug_anneal_epochs=0,
                    tau_init=None, tau_lr=0.0, output_lr_factor=1.0, conv_lr_factor=1.0,
                    conv_init="random", delay_layers=[], freeze=[])
    # options that came later are not in older runs, where they were off
    other = {k: config[k] for k, v in expected.items() if k in config and config[k] != v}
    other.update({k: config[k] for k, off in (("aug_mirror", 0), ("aug_aspect", 1))
                  if config.get(k, off) != off})
    if other:
        raise SystemExit(f"{run_dir} uses settings this script does not have: {other}")
    if max(config["val_subjects"]) > LAST_TRAINING_SUBJECT:
        raise SystemExit("Validation subjects must be training subjects")
    log = (run_dir / "train.log").read_text()
    parts = []
    for split in ("training", "validation"):
        found = re.search(rf"Encoding {split}: (?:loaded from|saved to) (\S+\.npz)", log)
        if not found:
            raise SystemExit(f"No encoded {split} recordings named in {run_dir / 'train.log'}")
        parts.append(load_cache(found.group(1), config["example_timesteps"]))
    with open(run_dir / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    if [len(p[1]) for p in parts] != [int(rows[-1]["train_total"]), int(rows[-1]["val_total"])]:
        raise SystemExit(f"The recordings do not match {run_dir / 'metrics.csv'}")
    return config, parts[0], parts[1], rows


def check_backward(device):
    """Largest relative difference between LIF.backward and autograd, on random input."""
    torch.manual_seed(0)
    a, b = float(np.exp(-1 / 5.0)), float(np.exp(-1 / 50.0))
    steps, neurons = 300, 200
    x = (torch.rand(steps, neurons, device=device) < 0.1).float() * 6.0
    x = x * torch.rand(neurons, device=device)
    target = torch.randn(steps, neurons, device=device)
    ours = x.clone().requires_grad_()
    spikes = LIF.apply(ours, a, b, SLOPE)
    (spikes * target).sum().backward()

    theirs = x.clone().requires_grad_()
    i = v = torch.zeros(neurons, device=device)
    total, same = 0.0, True
    for t in range(steps):
        if t > 0:
            i = a * i + theirs[t - 1]
        u = b * v + (1.0 - b) * i
        s = Step.apply(u, SLOPE)
        same = same and bool((s == spikes[t]).all())
        v = u * (1.0 - s.detach())
        total = total + (s * target[t]).sum()
    total.backward()
    difference = (ours.grad - theirs.grad).norm() / theirs.grad.norm()
    print(f"Backward pass: {int(spikes.sum())} spikes, the same as step by step: {same}; gradient "
          f"differs from autograd by {100 * difference.item():.3f}% (below 1% is fine)")


def check(run_dir, args, device):
    config, _, (x, y), rows = load_reference(run_dir)
    network = Network(config, args.slope, device)
    epoch = int(rows[-1]["epoch"])
    network.load(run_dir / "checkpoints", epoch)
    correct, counts = predict(network, x, y, config["batch_size"])
    with open(run_dir / "spikes.csv") as f:
        logged = {r["layer"]: float(r["mean_per_neuron"]) for r in csv.DictReader(f)
                  if int(r["epoch"]) == epoch and r["split"] == "validation"}
    print(f"{run_dir.name}, epoch {epoch}: {100 * correct / len(y):.1f}% here, "
          f"{100 * int(rows[-1]['val_correct']) / len(y):.1f}% logged by mlGeNN")
    print("  spikes per neuron, here / mlGeNN: " + ", ".join(
        f"{name} {counts[name].mean():.1f} / {logged[name]:.1f}" for name in SPIKING))


def train(run_dir, args, device):
    config, (train_x, train_y), (val_x, val_y), rows = load_reference(run_dir)
    subjects = config["val_subjects"]
    epochs = args.epochs or config["epochs"]
    warmup = config["warmup_epochs"] if args.warmup_epochs is None else args.warmup_epochs
    if not 0 <= warmup < epochs:
        raise SystemExit("--warmup-epochs must be below --epochs")
    lr = args.lr or config["lr"]
    name = f"sg_{min(subjects):02d}-{max(subjects):02d}_seed{config['seed']}"
    if args.keep_conv:
        name += "_epconv"
    if args.tag:
        name += f"_{args.tag}"
    out = args.results.resolve() / f"dvs_gesture_{datetime.now():%Y%m%d_%H%M%S}_{name}"
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(parents=True)
    for file, command in (("git_commit.txt", ("rev-parse", "HEAD")),
                          ("git_status.txt", ("status", "--short"))):
        done = subprocess.run(["git", *command], cwd=ROOT, capture_output=True, text=True)
        (out / file).write_text(done.stdout)
    changed = dict(run=name, epochs=epochs, warmup_epochs=warmup, lr=lr,
                   training="surrogate gradient", surrogate_slope=args.slope,
                   eventprop_run=str(run_dir), reg_strength=[0.0, 0.0], grad_limit=None,
                   keep_conv=args.keep_conv, torch=torch.__version__)
    (out / "run_config.json").write_text(json.dumps({**config, **changed}, indent=2))

    def say(text):
        print(text, flush=True)
        with open(out / "train.log", "a") as f:
            f.write(text + "\n")

    say(f"\n=== {name}\nRun directory: {out}\nEventProp run: {run_dir.name}")
    say(f"Train: {len(train_x)}, validation: {len(val_x)} (subjects "
        f"{', '.join(map(str, subjects))}), {epochs} epochs, lr {lr}, slope {args.slope}")
    network = Network(config, args.slope, device)
    network.load(run_dir / "checkpoints", "initial")
    if args.keep_conv:
        last = int(rows[-1]["epoch"])
        network.load(run_dir / "checkpoints", last, CONV, trainable=False)
        say(f"conv1-3: weights of the EventProp run at epoch {last}, not trained")
    network.save(checkpoints, "initial")
    trained = [w for w in network.weights.values() if w.requires_grad]
    optimiser = torch.optim.Adam(trained, lr=lr)
    augment_rng = np.random.default_rng(config["seed"])
    order_rng = np.random.default_rng((config["seed"], 3))
    size = config["batch_size"]
    part_size = -(-size // args.split)

    for epoch in range(epochs):
        start = perf_counter()
        epoch_lr = lr * lr_factor(epoch, epochs, warmup)
        for group in optimiser.param_groups:
            group["lr"] = epoch_lr
        sources = draw_sources(config, augment_rng, len(train_x))
        order = order_rng.permutation(len(train_x))
        correct, losses, counts = 0, [], {n: [] for n in SPIKING}
        for first in range(0, len(order), size):
            batch = order[first:first + size]
            optimiser.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for begin in range(0, len(batch), part_size):
                part = batch[begin:begin + part_size]
                readout, spikes = network(make_input([train_x[k] for k in part], sources[part],
                                                     network.steps, device))
                y = torch.from_numpy(train_y[part]).to(device)
                loss = F.cross_entropy(readout, y) * (len(part) / len(batch))
                loss.backward()
                batch_loss += loss.item()
                correct += int((readout.argmax(1) == y).sum())
                for n in SPIKING:
                    counts[n].append(spikes[n])
            if not all(torch.isfinite(w.grad).all() for w in trained):
                raise FloatingPointError(f"Gradient is not finite in epoch {epoch}")
            optimiser.step()
            losses.append(batch_loss)
        network.save(checkpoints, epoch)
        val_correct, val_counts = predict(network, val_x, val_y, size)
        seconds = perf_counter() - start
        append_row(out / "metrics.csv", METRICS, dict(
            epoch=epoch, train_correct=correct, train_total=len(train_x),
            train_loss=np.mean(losses), val_correct=val_correct, val_total=len(val_x),
            seconds=round(seconds, 1), lr=epoch_lr))
        for split, values in (("train", {n: np.concatenate(c) for n, c in counts.items()}),
                              ("validation", val_counts)):
            for n in SPIKING:
                append_row(out / "spikes.csv", ACTIVITY,
                           dict(epoch=epoch, split=split, layer=n, **activity_stats(values[n])))
        say(f"Epoch {epoch}: train {100 * correct / len(train_x):.1f}%, validation "
            f"{100 * val_correct / len(val_x):.1f}%, loss {np.mean(losses):.4f}, "
            f"{seconds:.0f} s, spikes per neuron "
            + " ".join(f"{val_counts[n].mean():.0f}" for n in SPIKING)
            + (f", GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
               if epoch == 0 else ""))

    with open(out / "metrics.csv") as f:
        ours = list(csv.DictReader(f))
    last = min(20, len(ours))
    if epochs == config["epochs"]:
        mean = [100 * np.mean([int(r["val_correct"]) / int(r["val_total"]) for r in table[-last:]])
                for table in (ours, rows)]
        say(f"Validation, mean of the last {last} epochs: surrogate gradient {mean[0]:.1f}%, "
            f"EventProp {mean[1]:.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+", help="finished EventProp runs")
    parser.add_argument("--check", action="store_true", help="compare with mlGeNN, no training")
    parser.add_argument("--epochs", type=int, help="default: as the EventProp run")
    parser.add_argument("--warmup-epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--slope", type=float, default=SLOPE, help="of the fast sigmoid")
    parser.add_argument("--split", type=int, default=1,
                        help="compute each batch in this many parts, if the GPU memory is short")
    parser.add_argument("--keep-conv", action="store_true",
                        help="fix conv1-3 at the final EventProp weights, train hidden and output")
    parser.add_argument("--tag", help="added to the run name")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found by PyTorch")
    device = torch.device("cuda")
    run_dirs = [d.resolve() for d in args.run_dirs]
    if args.check:
        check_backward(device)
        for run_dir in run_dirs:
            check(run_dir, args, device)
        return
    for run_dir in run_dirs:
        train(run_dir, args, device)


if __name__ == "__main__":
    main()
