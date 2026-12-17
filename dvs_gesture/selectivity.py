"""Selectivity of neurons and channels, for our network and the reference network side by side.

    python selectivity.py COUNTS.npz [COUNTS.npz ...] [--out DIR] [--shuffles N] [--seed S]

COUNTS.npz hold the spikes of every neuron in every recording, as our_rates.py
(per_recording_counts.npz) and reference_rates.py (per_recording_counts_<checkpoint>_<window>.npz)
save them. Compare our 4 s trial with the reference's first4s files. Needs only numpy and
matplotlib, so it runs in either environment.

Measures per layer (the input is included as a baseline):
  silent in a recording    share of the neurons without a spike in one recording (mean over them)
  silent for a gesture     share without a spike in every recording of one gesture (mean over
                           gestures; includes the dead ones)
  dead                     share without a spike in any recording
  population sparseness    per recording, how unevenly the spikes are spread over the neurons:
                           0 all fire at the same rate, 1 one neuron fires them all (Treves-Rolls,
                           normalised as in Vinje and Gallant 2000)
  lifetime sparseness      per neuron, the same over its mean rate for each gesture: 0 the same
                           rate for every gesture, 1 only for one gesture
  eta squared              per neuron, the share of the variance of its rate over the recordings
                           that the gesture explains (one-way ANOVA effect size); it does not grow
                           with recording-to-recording noise as lifetime sparseness does
For the last two the gestures are also shuffled across the recordings (--shuffles times): that is
what noise alone reaches with this many recordings. The conv layers are measured per channel too
(spikes summed over the positions), which removes the selectivity that only comes from where a
neuron looks (a hand wave reaches only the neurons of the upper corners).

Files in --out (default: RESULTS/selectivity):
  within_recording.png      per layer: rate of each neuron in each recording, silent neurons per
                            recording, population sparseness per recording
  silence.png               the three kinds of silence per layer
  gesture_selectivity.png   per layer: lifetime sparseness and eta squared of the neurons and of
                            the channels, with the shuffled control (dashed)
  selectivity_by_layer.png  all measures against depth
  tuning_<layer>.png        mean rate per gesture of every unit with spikes (channels of the conv
                            layers, neurons of hidden and output), each scaled to its highest,
                            sorted by preferred gesture
  selectivity.csv, summary.txt
"""
import argparse
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = Path(os.environ.get("DVS_GESTURE_RESULTS", ROOT / "results"))
ORDER = ("input", "conv1", "conv2", "conv3", "hidden", "output")
COLOURS = ("tab:purple", "tab:blue", "tab:green", "tab:red", "tab:brown", "tab:olive")
FLOOR_HZ = 0.1
TOP_HZ = 1000.0


def load(path):
    with np.load(path) as f:
        layers = [str(l) for l in f["layers"]]
        return dict(label=str(f["label"]), note=str(f["note"]), path=path,
                    classes=[str(c) for c in f["classes"]], labels=f["labels"].astype(int),
                    subjects=f["subjects"].astype(int), seconds=f["seconds"].astype(float),
                    counts={l: f[f"counts_{l}"].astype(float) for l in layers},
                    shapes={l: tuple(int(s) for s in np.atleast_1d(f[f"shape_{l}"]))
                            for l in layers})


def sparseness(r, axis):
    """Treves-Rolls sparseness along axis, 0 (all equal) to 1 (one alone); nan where all are 0."""
    n = r.shape[axis]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (1 - r.mean(axis=axis) ** 2 / (r ** 2).mean(axis=axis)) / (1 - 1 / n)


def class_means(rates, labels, classes):
    """(gestures, units): mean rate of every unit for each gesture."""
    return np.stack([rates[labels == c].mean(axis=0) for c in classes])


def eta_squared(rates, labels, classes):
    """Share of each unit's variance over recordings explained by the gesture; nan if constant."""
    grand = rates.mean(axis=0)
    total = ((rates - grand) ** 2).sum(axis=0)
    between = sum((labels == c).sum() * (rates[labels == c].mean(axis=0) - grand) ** 2
                  for c in classes)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, between / total, np.nan)


def per_channel(counts, shape):
    """Spikes of every channel (summed over positions; neuron ids in (H, W, C) order)."""
    height, width, channels = shape
    return counts.reshape(len(counts), height * width, channels).sum(axis=1)


def measure(net, counts, rng, shuffles):
    """All measures for one layer; counts (recordings, units)."""
    labels = net["labels"]
    classes = np.unique(labels)
    rates = counts / net["seconds"][:, None]
    silent = counts == 0
    lifetime_shuffled, eta_shuffled = [], []
    for _ in range(shuffles):
        mixed = rng.permutation(labels)
        lifetime_shuffled.append(sparseness(class_means(rates, mixed, classes), axis=0))
        eta_shuffled.append(eta_squared(rates, mixed, classes))
    return dict(
        rates=rates, classes=classes, means=class_means(rates, labels, classes),
        silent_recording=silent.mean(axis=1),
        silent_gesture=float(np.mean([silent[labels == c].all(axis=0).mean() for c in classes])),
        dead=float(silent.all(axis=0).mean()),
        population=sparseness(rates, axis=1),
        lifetime=sparseness(class_means(rates, labels, classes), axis=0),
        eta=eta_squared(rates, labels, classes),
        lifetime_shuffled=np.concatenate(lifetime_shuffled) if shuffles else np.array([]),
        eta_shuffled=np.concatenate(eta_shuffled) if shuffles else np.array([]))


def finite(v):
    v = np.asarray(v, dtype=float)
    return v[np.isfinite(v)]


def median(v):
    v = finite(v)
    return float(np.median(v)) if len(v) else float("nan")


def quartiles(v):
    v = finite(v)
    return np.percentile(v, (50, 25, 75)) if len(v) else np.full(3, np.nan)


def fractions(v):
    return np.full(len(v), 1.0 / max(len(v), 1))


def save(fig, path, title):
    fig.suptitle(title, fontsize=18)
    # room for every line of the title
    lines = title.count("\n") + 1
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 * lines / fig.get_figheight()))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_within(path, title, nets, layers, results, colours):
    fig, axes = plt.subplots(len(layers), 3, figsize=(24, 4.2 * len(layers)), squeeze=False)
    log_bins = np.logspace(np.log10(FLOOR_HZ), np.log10(TOP_HZ), 61)
    bins = np.linspace(0, 1, 41)
    for row, layer in zip(axes, layers):
        for net in nets:
            m = results.get((net["label"], layer, "neuron"))
            if m is None:
                continue
            colour = colours[net["label"]]
            r = m["rates"].ravel()
            row[0].hist(np.clip(r, FLOOR_HZ, TOP_HZ), bins=log_bins, weights=fractions(r),
                        color=colour, alpha=0.45,
                        label=f"{net['label']}: median {np.median(r):.1f} Hz")
            s = m["silent_recording"]
            row[1].hist(s, bins=bins, weights=fractions(s), color=colour, alpha=0.45,
                        label=f"mean {100 * s.mean():.0f}%")
            p = finite(m["population"])
            row[2].hist(p, bins=bins, weights=fractions(p), color=colour, alpha=0.45,
                        label=f"median {median(p):.2f}")
        row[0].set_xscale("log")
        row[0].set_title(f"{layer}: rate of each neuron in each recording", fontsize=14, loc="left")
        row[1].set_title(f"{layer}: neurons silent in the recording", fontsize=14, loc="left")
        row[2].set_title(f"{layer}: population sparseness of the recording", fontsize=14,
                         loc="left")
        row[0].set_ylabel("fraction of neurons x recordings", fontsize=12)
        row[1].set_ylabel("fraction of recordings", fontsize=12)
        row[2].set_ylabel("fraction of recordings", fontsize=12)
        for ax in row:
            ax.legend(fontsize=11, frameon=False)
            ax.tick_params(labelsize=11)
    axes[-1, 0].set_xlabel(f"spikes per second (silent at {FLOOR_HZ} Hz)", fontsize=13)
    axes[-1, 1].set_xlabel("share of the neurons", fontsize=13)
    axes[-1, 2].set_xlabel("0: all neurons fire alike, 1: one neuron fires all", fontsize=13)
    save(fig, path, title)


def plot_silence(path, title, nets, layers, results, colours):
    kinds = (("silent_recording", "silent in one recording (mean over recordings)"),
             ("silent_gesture", "silent for a whole gesture (mean over gestures)"),
             ("dead", "silent in every recording (dead)"))
    fig, axes = plt.subplots(1, 3, figsize=(24, 6.5), sharey=True)
    width = 0.8 / len(nets)
    for ax, (key, heading) in zip(axes, kinds):
        for k, net in enumerate(nets):
            x, v = [], []
            for i, layer in enumerate(layers):
                m = results.get((net["label"], layer, "neuron"))
                if m is not None:
                    x.append(i + (k - (len(nets) - 1) / 2) * width)
                    v.append(100 * np.mean(m[key]))
            ax.bar(x, v, width, color=colours[net["label"]], label=net["label"])
        ax.set_xticks(range(len(layers)), layers)
        ax.set_title(heading, fontsize=14, loc="left")
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(labelsize=12)
    axes[0].set_ylabel("% of the neurons", fontsize=13)
    axes[0].legend(fontsize=11, frameon=False)
    save(fig, path, title)


def plot_selectivity(path, title, nets, layers, results, colours):
    panels = (("neuron", "lifetime"), ("neuron", "eta"), ("channel", "lifetime"),
              ("channel", "eta"))
    names = {"lifetime": "lifetime sparseness", "eta": "eta squared"}
    fig, axes = plt.subplots(len(layers), 4, figsize=(28, 4.2 * len(layers)), squeeze=False)
    bins = np.linspace(0, 1, 41)
    for row, layer in zip(axes, layers):
        for ax, (unit, key) in zip(row, panels):
            drawn = False
            for net in nets:
                m = results.get((net["label"], layer, unit))
                if m is None:
                    continue
                drawn = True
                colour = colours[net["label"]]
                v, s = finite(m[key]), finite(m[f"{key}_shuffled"])
                ax.hist(v, bins=bins, weights=fractions(v), color=colour, alpha=0.45,
                        label=f"{net['label']}: median {median(v):.2f}")
                if len(s):
                    ax.hist(s, bins=bins, weights=fractions(s), histtype="step", ls="--",
                            lw=1.5, color=colour, label=f"shuffled: {median(s):.2f}")
            if not drawn:
                ax.axis("off")
                continue
            ax.set_title(f"{layer}: {names[key]} of the {unit}s", fontsize=14, loc="left")
            ax.set_ylabel(f"fraction of {unit}s", fontsize=12)
            ax.legend(fontsize=10, frameon=False)
            ax.tick_params(labelsize=11)
    for ax, (_, key) in zip(axes[-1], panels):
        ax.set_xlabel("0: same rate for every gesture, 1: one gesture only" if key == "lifetime"
                      else "share of the variance explained by the gesture", fontsize=12)
    save(fig, path, title)


def plot_by_layer(path, title, nets, layers, results, colours):
    fig, axes = plt.subplots(2, 3, figsize=(24, 12))
    x = np.arange(len(layers))
    panels = ((axes[0, 0], "silent_recording", "% silent in one recording (mean)"),
              (axes[0, 1], "silent_gesture", "% silent for a whole gesture (mean)"),
              (axes[0, 2], "dead", "% dead"))
    for net in nets:
        colour = colours[net["label"]]
        have = [i for i, l in enumerate(layers) if (net["label"], l, "neuron") in results]
        units = {u: [results[net["label"], layers[i], u] if (net["label"], layers[i], u) in results
                     else None for i in have] for u in ("neuron", "channel")}
        for ax, key, _ in panels:
            ax.plot(x[have], [100 * np.mean(m[key]) for m in units["neuron"]], "o-",
                    color=colour, lw=2, ms=8, label=net["label"])
        q = np.array([quartiles(m["population"]) for m in units["neuron"]])
        axes[1, 0].errorbar(x[have], q[:, 0], yerr=[q[:, 0] - q[:, 1], q[:, 2] - q[:, 0]],
                            fmt="o-", color=colour, lw=2, ms=8, capsize=4, label=net["label"])
        for ax, key in ((axes[1, 1], "lifetime"), (axes[1, 2], "eta")):
            q = np.array([quartiles(m[key]) for m in units["neuron"]])
            ax.errorbar(x[have], q[:, 0], yerr=[q[:, 0] - q[:, 1], q[:, 2] - q[:, 0]],
                        fmt="o-", color=colour, lw=2, ms=8, capsize=4,
                        label=f"{net['label']}, neurons")
            ax.plot(x[have], [median(m[f"{key}_shuffled"]) for m in units["neuron"]], "--",
                    color=colour, lw=1, label="shuffled")
            channels = [(i, m) for i, m in zip(have, units["channel"]) if m is not None]
            if channels:
                ax.plot([i for i, _ in channels], [median(m[key]) for _, m in channels], "s:",
                        color=colour, ms=9, mfc="white", mew=2, label="channels")
    headings = ((axes[1, 0], "population sparseness per recording (median, quartiles)"),
                (axes[1, 1], "lifetime sparseness per neuron (median, quartiles)"),
                (axes[1, 2], "eta squared per neuron (median, quartiles)"))
    for ax, heading in [(a, h) for a, _, h in panels] + list(headings):
        ax.set_xticks(x, layers)
        ax.set_title(heading, fontsize=14, loc="left")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=10, frameon=False)
    for ax in axes[1]:
        ax.set_ylim(0, 1)
    save(fig, path, title)


def plot_tuning(path, title, nets, layer, unit, results, names):
    present = [net for net in nets if (net["label"], layer, unit) in results]
    fig, axes = plt.subplots(len(present), 1, figsize=(22, 5.5 * len(present)), squeeze=False)
    for ax, net in zip(axes[:, 0], present):
        m = results[net["label"], layer, unit]
        top = m["means"].max(axis=0)
        active = top > 0
        scaled = m["means"][:, active] / top[active]
        # by preferred gesture, then the most selective first
        order = np.lexsort((-m["lifetime"][active], scaled.argmax(axis=0)))
        image = ax.imshow(scaled[:, order], aspect="auto", cmap="magma", vmin=0, vmax=1,
                          interpolation="nearest")
        ax.set_yticks(range(len(m["classes"])), [names[c] for c in m["classes"]], fontsize=11)
        ax.set_xlabel(f"{unit}s with spikes ({active.sum()} of {len(top)}), by preferred gesture",
                      fontsize=12)
        ax.set_title(f"{net['label']}: lifetime sparseness median {median(m['lifetime']):.2f} "
                     f"(shuffled {median(m['lifetime_shuffled']):.2f}), eta squared "
                     f"{median(m['eta']):.2f} (shuffled {median(m['eta_shuffled']):.2f})",
                     fontsize=14, loc="left")
        fig.colorbar(image, ax=ax, fraction=0.02, label="mean rate / the unit's highest")
    save(fig, path, title)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("counts", type=Path, nargs="+",
                        help="per_recording_counts npz of our_rates.py / reference_rates.py")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "selectivity")
    parser.add_argument("--shuffles", type=int, default=20,
                        help="shuffles of the gestures for the control")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    nets = [load(p.resolve()) for p in args.counts]
    if len({net["label"] for net in nets}) < len(nets):
        parser.error("two files have the same label")
    names = nets[0]["classes"]
    for net in nets[1:]:
        if net["classes"] != names:
            raise SystemExit(f"{net['path']} names the gestures differently")
    subjects = {net["label"]: sorted(set(net["subjects"].tolist())) for net in nets}
    if len({tuple(s) for s in subjects.values()}) > 1:
        print(f"Note: the files cover different subjects: {subjects}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    colours = dict(zip([net["label"] for net in nets], COLOURS))
    rng = np.random.default_rng(args.seed)

    layers = [l for l in ORDER if any(l in net["counts"] for net in nets)]
    results = {}
    rows = []
    for net in nets:
        for layer in layers:
            if layer not in net["counts"]:
                continue
            counts, shape = net["counts"][layer], net["shapes"][layer]
            units = {"neuron": counts}
            if len(shape) == 3 and layer != "input":
                units["channel"] = per_channel(counts, shape)
            for unit, c in units.items():
                m = measure(net, c, rng, args.shuffles)
                results[net["label"], layer, unit] = m
                rows.append(dict(
                    network=net["label"], layer=layer, unit=unit, units=c.shape[1],
                    recordings=c.shape[0], mean_hz=round(float(m["rates"].mean()), 3),
                    silent_in_recording=round(float(m["silent_recording"].mean()), 4),
                    silent_for_gesture=round(m["silent_gesture"], 4), dead=round(m["dead"], 4),
                    population_sparseness=round(median(m["population"]), 4),
                    lifetime_sparseness=round(median(m["lifetime"]), 4),
                    lifetime_shuffled=round(median(m["lifetime_shuffled"]), 4),
                    eta_squared=round(median(m["eta"]), 4),
                    eta_shuffled=round(median(m["eta_shuffled"]), 4)))

    sources = "".join(f"\n{net['label']}: {net['note']}" for net in nets)
    plot_within(out / "within_recording.png", f"Within single recordings{sources}", nets,
                layers, results, colours)
    plot_silence(out / "silence.png", f"Silent neurons{sources}", nets, layers, results,
                 colours)
    plot_selectivity(out / "gesture_selectivity.png",
                     f"Selectivity for the gesture (dashed: gestures shuffled){sources}", nets,
                     layers, results, colours)
    plot_by_layer(out / "selectivity_by_layer.png", f"Against depth{sources}", nets, layers,
                  results, colours)
    for layer in layers:
        if layer == "input":
            continue
        unit = "channel" if any((net["label"], layer, "channel") in results for net in nets) \
            else "neuron"
        plot_tuning(out / f"tuning_{layer}.png",
                    f"{layer}: mean rate per gesture of each {unit}, scaled to its highest",
                    nets, layer, unit, results, names)

    with open(out / "selectivity.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"{net['label']}: {net['path']}\n  {net['note']}, {len(net['labels'])} recordings, "
             f"subjects {subjects[net['label']]}" for net in nets]
    lines.append(f"\nMedians; lifetime and eta squared with the shuffled control ({args.shuffles} "
                 "shuffles) after the slash; silence in % of the units")
    header = (f"{'network':<40} {'layer':<7} {'unit':<7} {'units':>6} {'Hz':>7} {'silent':>7} "
              f"{'gesture':>7} {'dead':>6} {'pop.sp':>6} {'lifetime':>11} {'eta sq':>11}")
    lines.append(header)
    for r in rows:
        lines.append(f"{r['network'][:40]:<40} {r['layer']:<7} {r['unit']:<7} {r['units']:>6} "
                     f"{r['mean_hz']:7.2f} {100 * r['silent_in_recording']:6.1f}% "
                     f"{100 * r['silent_for_gesture']:6.1f}% {100 * r['dead']:5.1f}% "
                     f"{r['population_sparseness']:6.2f} "
                     f"{r['lifetime_sparseness']:5.2f}/{r['lifetime_shuffled']:<5.2f} "
                     f"{r['eta_squared']:5.2f}/{r['eta_shuffled']:<5.2f}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"Figures and tables in {out}")


if __name__ == "__main__":
    main()
