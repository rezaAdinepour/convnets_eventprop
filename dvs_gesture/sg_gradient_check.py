"""The surrogate gradient against finite differences, on the weights and recordings of gradient_check.py.

    python sg_gradient_check.py GRADIENT_CHECK_DIR [--slope 9.7] [--directions 2 4]

GRADIENT_CHECK_DIR is a folder made by gradient_check.py, with gradients.npz: the EventProp gradients
(with and without the adjoint clipping) and the training recordings it used. Runs in the PyTorch
environment of surrogate.py, whose network follows the time steps of GeNN. Same run, checkpoint,
recordings and loss (mean cross-entropy of the readout, no regulariser). Per layer:

  the surrogate gradient (autograd through the fast sigmoid of surrogate.py, reset not differentiated)
  its cosine with EventProp's gradient
  finite differences of the loss, here in PyTorch, along the surrogate gradient, the EventProp
  gradient, random halves of each, and random directions, at the steps of gradient_check.py

and reports for both gradients the ratio finite difference / predicted slope along the gradient, and
the alignment: that ratio divided by the same ratio over the random directions. A gradient that
points the right way gives about 1, whatever its scale; gradient_check.py gets 1.0 for the output
layer. Results go to sg_gradient_check/ inside GRADIENT_CHECK_DIR (summary.txt, sg_gradient_check.csv).
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from surrogate import LAYERS, SLOPE, Network, load_cache, make_input

# settings that change the forward pass; this script has the defaults only
FORWARD = dict(encoding="evdownsampling", synapse="exponential", subtract_reset=False,
               downsample="pool", hidden=True, readout="avg_var_exp_weight", readout_start_ms=None,
               recurrent_weight_sd=0.0, adapt_beta=0.0, delay_layers=[], tau_layers=[])


def read_check(folder):
    text = (folder / "summary.txt").read_text()
    run_dir = Path(re.search(r"^Run: (.+)$", text, re.M).group(1))
    epoch = int(re.search(r"^Checkpoint: epoch (\d+)$", text, re.M).group(1))
    steps = [float(s) for s in re.search(r"^Steps: \[(.+)\]", text, re.M).group(1).split(",")]
    return run_dir, epoch, steps


def training_recordings(run_dir, config):
    """The encoded training recordings in the order of train.py and gradient_check.py."""
    other = {k: config[k] for k, v in FORWARD.items() if config.get(k, v) not in (v, None)
             and not (v == [] and not config.get(k))}
    if other:
        raise SystemExit(f"{run_dir} uses settings this script does not have: {other}")
    log = (run_dir / "train.log").read_text()
    found = re.search(r"Encoding training: (?:loaded from|saved to) (\S+\.npz)", log)
    parent = re.search(r"^EventProp run: (\S+)$", log, re.M)
    if not found and parent:
        # a surrogate.py run: it used the encoded recordings of its EventProp run (same fold)
        log = (run_dir.parent / parent.group(1) / "train.log").read_text()
        found = re.search(r"Encoding training: (?:loaded from|saved to) (\S+\.npz)", log)
    if not found:
        raise SystemExit(f"No encoded training recordings named in {run_dir / 'train.log'}")
    return load_cache(found.group(1), config["example_timesteps"])


def to_torch(network, name, flat):
    """A weight vector in mlGeNN's order (as the checkpoints keep it) in the layout used here."""
    w = np.asarray(flat, dtype=np.float64).reshape(network.shapes[name])
    if name != "output":
        w = np.transpose(w, (3, 2, 0, 1))
    return torch.tensor(np.ascontiguousarray(w), dtype=torch.float64, device=network.device)


def mean_loss(network, x, y, batch_size, grad=False):
    """Mean cross-entropy over x; with grad, also its gradient in .grad of every weight."""
    for w in network.weights.values():
        w.grad = None
    total = 0.0
    for start in range(0, len(x), batch_size):
        part = slice(start, start + batch_size)
        labels = torch.from_numpy(y[part]).to(network.device)
        with torch.set_grad_enabled(grad):
            readout, _ = network(make_input(x[part], None, network.steps, network.device))
            loss = F.cross_entropy(readout.double(), labels, reduction="sum")
            if grad:
                (loss / len(x)).backward()
        total += float(loss)
    return total / len(x)


def unit(v):
    return v / v.norm()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check_dir", type=Path)
    parser.add_argument("--slope", type=float, default=SLOPE)
    parser.add_argument("--directions", type=int, nargs=2, default=[2, 4], metavar=("HALF", "RANDOM"),
                        help="random halves of each gradient, and random directions, per layer")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    check_dir = args.check_dir.resolve()
    if not (check_dir / "gradients.npz").exists():
        raise SystemExit(f"{check_dir} has no gradients.npz: run gradient_check.py again")
    run_dir, epoch, steps = read_check(check_dir)
    config = json.loads((run_dir / "run_config.json").read_text())
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    train_x, train_y = training_recordings(run_dir, config)
    saved = np.load(check_dir / "gradients.npz")
    chosen = saved["chosen"]
    x, y = [train_x[i] for i in chosen], train_y[chosen]
    batch_size = config["batch_size"]

    network = Network(config, args.slope, device)
    network.load(run_dir / "checkpoints", epoch)
    out = check_dir / "sg_gradient_check"
    out.mkdir(exist_ok=True)
    summary = open(out / "summary.txt", "w")

    def report(line=""):
        print(line, flush=True)
        summary.write(line + "\n")

    loss0 = mean_loss(network, x, y, batch_size, grad=True)
    sg = {n: w.grad.detach().double().clone() for n, w in network.weights.items()}
    ep = {n: to_torch(network, n, saved[f"{n}_no_clip"]) for n in LAYERS}
    ep_clip = {n: to_torch(network, n, saved[f"{n}_clip"]) for n in LAYERS}
    report(f"Run: {run_dir}\nCheckpoint: epoch {epoch}, {len(x)} training recordings of "
           f"gradient_check.py, no regulariser\nSurrogate slope {args.slope}, device {device}\n"
           f"Loss here: {loss0:.6f}; in mlGeNN (gradient_check.py): {float(saved['loss']):.6f}")

    def cos(a, b):
        return float((a * b).sum() / (a.norm() * b.norm()))

    report("\nGradient norms and cosines:")
    report(f"  {'layer':<8}{'|SG|':>11}{'|EP|':>11}{'cos(SG, EP)':>13}{'cos(SG, EP clip)':>18}")
    for n in LAYERS:
        report(f"  {n:<8}{float(sg[n].norm()):11.3e}{float(ep[n].norm()):11.3e}"
               f"{cos(sg[n], ep[n]):13.3f}{cos(sg[n], ep_clip[n]):18.3f}")

    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    halves, randoms = args.directions
    rows = []
    with torch.no_grad():
        for n in LAYERS:
            w = network.weights[n]
            w0 = w.detach().clone()
            norm = float(w0.double().norm())
            dirs = [("sg", unit(sg[n])), ("ep", unit(ep[n]))]
            for name, g in (("sg", sg[n]), ("ep", ep[n])):
                for k in range(halves):
                    mask = (torch.rand(g.shape, generator=rng) < 0.5).to(g.device)
                    dirs.append((f"{name}_half{k + 1}", unit(g * mask)))
            for k in range(randoms):
                r = torch.randn(g.shape, generator=rng, dtype=torch.float64).to(g.device)
                dirs.append((f"random{k + 1}", unit(r)))
            for label, d in dirs:
                for step in steps:
                    eps = step * norm
                    losses = []
                    for sign in (1, -1):
                        w.copy_((w0.double() + sign * eps * d).float())
                        losses.append(mean_loss(network, x, y, batch_size))
                    rows.append(dict(layer=n, direction=label, step=step, eps=eps,
                                     loss_plus=losses[0], loss_minus=losses[1],
                                     fd=(losses[0] - losses[1]) / (2 * eps),
                                     sg=float((sg[n] * d).sum()), ep=float((ep[n] * d).sum())))
                print(f"  {n} {label} done", flush=True)
            w.copy_(w0)

    with open(out / "sg_gradient_check.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def select(n, step, prefix):
        return [r for r in rows if r["layer"] == n and r["step"] == step
                and r["direction"].startswith(prefix)]

    for key, title in (("sg", "surrogate gradient"), ("ep", "EventProp")):
        report(f"\n{title}: finite difference / predicted slope along its own gradient (1 = right)")
        report(f"  {'layer':<8}" + "".join(f"{f'step {s}':>13}" for s in steps))
        for n in LAYERS:
            report(f"  {n:<8}" + "".join(
                f"{select(n, s, key)[0]['fd'] / select(n, s, key)[0][key]:13.3f}" for s in steps))
    report("\nAlignment: the ratio along the gradient over the ratio over random directions "
           "(about 1 = right direction)")
    report(f"  {'layer':<8}" + "".join(f"{f'SG {s}':>11}{f'EP {s}':>11}" for s in steps))
    for n in LAYERS:
        parts = []
        for s in steps:
            randoms_ = select(n, s, "random")
            fd_random = np.mean([abs(r["fd"]) for r in randoms_])
            for key in ("sg", "ep"):
                along = select(n, s, key)[0]
                ratio_random = fd_random / np.mean([abs(r[key]) for r in randoms_])
                parts.append(f"{along['fd'] / along[key] / ratio_random:11.2f}")
        report(f"  {n:<8}" + "".join(parts))
    report("\nRandom directions, mean |slope|: finite difference, surrogate gradient, EventProp")
    for n in LAYERS:
        parts = []
        for s in steps:
            sel = select(n, s, "random")
            parts.append(" / ".join(f"{np.mean([abs(r[k]) for r in sel]):.2e}"
                                    for k in ("fd", "sg", "ep")))
        report(f"  {n:<8}" + "   ".join(parts))
    report(f"\nResults in {out}")
    summary.close()


if __name__ == "__main__":
    main()
