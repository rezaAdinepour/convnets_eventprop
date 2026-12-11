"""What the network sees: compare the encoded input of a few classes.

    python input_stats.py                       # air drums, air guitar, clapping, arm roll
    python input_stats.py --classes 8 9 --out results/input_drums_guitar

Uses the same encoded recordings as training (EvDownsampling, 34x34x2, first 4 s), from
the cache, for all 23 training subjects. The test set is not used.

Figures in --out:
  event_rate.png   input spikes per second over the trial, ON and OFF, whole frame and centre
                   (mean and spread over recordings of each class)
  on_fraction.png  share of ON spikes over the trial
  density.png      mean spike count per pixel in 1 s windows, and the difference of the
                   first two classes over the whole trial
  rhythm.png       power spectrum of the spike rate (which movement frequencies are there)
  examples.png     spike rate of a few single recordings per class
  summary.txt      one row per class (all 11 classes)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tonic.datasets import DVSGesture

from data import (BORDER, DATA_DIR, CACHE_DIR, EVDOWNSAMPLING_PARAMS, INPUT_SHAPE, NUM_CLASSES,
                  RESULTS_DIR, VALIDATION_SUBJECTS, encode_recordings, load_dataset,
                  split_train_validation)

CLASSES = (8, 9, 0, 7)  # air drums, air guitar, hand clapping, arm roll
COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown")
POLARITIES = ("OFF", "ON")
CROP_MS = 4000
RATE_BIN_MS = 50
RHYTHM_BIN_MS = 10
WINDOW_MS = 1000
EXAMPLES = 4
WIDTH, HEIGHT, _ = INPUT_SHAPE


def spike_table(spikes):
    """(time ms, x, y, polarity) of every input spike of one recording."""
    counts = np.diff(spikes.end_spikes, prepend=0)
    neuron = np.repeat(np.arange(len(counts)), counts)
    # ml_genn's id: p + 2 x + 2 WIDTH y
    return (spikes.spike_times, (neuron // 2) % WIDTH, neuron // (2 * WIDTH), neuron % 2)


def rates(table, bin_ms, centre):
    """Spikes per second in bins of bin_ms: (polarity, region (all, centre), bin)."""
    t, x, y, p = table
    edges = np.arange(0, CROP_MS + bin_ms, bin_ms)
    inside = ((x >= BORDER + centre) & (x < WIDTH - BORDER - centre)
              & (y >= BORDER + centre) & (y < HEIGHT - BORDER - centre))
    out = np.zeros((2, 2, len(edges) - 1))
    for pol in range(2):
        for region, mask in enumerate((p == pol, (p == pol) & inside)):
            out[pol, region] = np.histogram(t[mask], edges)[0] * 1000.0 / bin_ms
    return out


def density(table, start_ms, stop_ms):
    t, x, y, _ = table
    keep = (t >= start_ms) & (t < stop_ms)
    image = np.zeros((HEIGHT, WIDTH))
    np.add.at(image, (y[keep], x[keep]), 1)
    return image


def spectrum(table):
    """Power of the total spike rate (10 ms bins), mean removed, normalised to sum 1."""
    t = table[0]
    rate = np.histogram(t, np.arange(0, CROP_MS + RHYTHM_BIN_MS, RHYTHM_BIN_MS))[0].astype(float)
    power = np.abs(np.fft.rfft(rate - rate.mean())) ** 2
    return power / max(power.sum(), 1e-12)


def load_training(data, cache):
    """Spike tables, labels, subjects and dataset indices of all 23 training subjects."""
    dataset = load_dataset(data.resolve(), train=True)
    x, labels, order = [], [], []
    # the training run's two caches (fold 1)
    for indices, description in zip(split_train_validation(dataset, VALIDATION_SUBJECTS),
                                    ("Encoding training", "Encoding validation")):
        s, y, _ = encode_recordings(dataset, indices, "evdownsampling", description,
                                    cache_dir=cache.resolve(), crop_ms=CROP_MS,
                                    evd_params=EVDOWNSAMPLING_PARAMS)
        x += s
        labels.append(y)
        order += indices
    users = np.array([dataset.users[i] for i in order])
    print(f"{len(x)} recordings of {len(set(users))} subjects")
    return [spike_table(s) for s in x], np.concatenate(labels), users, np.array(order)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classes", type=int, nargs="+", default=list(CLASSES),
                        help="class indices: " + ", ".join(
                            f"{i} {name}" for i, name in enumerate(DVSGesture.classes)))
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "input_stats")
    parser.add_argument("--centre-margin", type=int, default=8,
                        help="pixels left out on each side for the centre region (of 32)")
    parser.add_argument("--seed", type=int, default=0, help="picks the example recordings")
    args = parser.parse_args()
    if len(args.classes) > len(COLORS) or not set(args.classes) <= set(range(NUM_CLASSES)):
        parser.error(f"give 1 to {len(COLORS)} classes between 0 and {NUM_CLASSES - 1}")
    names = DVSGesture.classes
    args.out.mkdir(parents=True, exist_ok=True)

    tables, labels, users, _ = load_training(args.data, args.cache)

    rate = np.array([rates(tb, RATE_BIN_MS, args.centre_margin) for tb in tables])
    power = np.array([spectrum(tb) for tb in tables])
    freqs = np.fft.rfftfreq(CROP_MS // RHYTHM_BIN_MS, RHYTHM_BIN_MS / 1000.0)
    band = (freqs >= 0.5) & (freqs <= 10.0)
    times = (np.arange(rate.shape[-1]) + 0.5) * RATE_BIN_MS / 1000.0
    members = {c: np.flatnonzero(labels == c) for c in range(NUM_CLASSES)}

    # spike rate over the trial
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey="row")
    for row, region in enumerate(("whole frame", f"centre ({WIDTH - 2 * BORDER - 2 * args.centre_margin} px square)")):
        for col, pol in enumerate((1, 0)):
            ax = axes[row, col]
            for c, color in zip(args.classes, COLORS):
                r = rate[members[c], pol, row]
                mean, sd = r.mean(axis=0), r.std(axis=0)
                ax.plot(times, mean, color=color, label=names[c])
                ax.fill_between(times, mean - sd, mean + sd, color=color, alpha=0.15)
            ax.set_title(f"{POLARITIES[pol]}, {region}")
            ax.set_ylabel("input spikes / s")
    for ax in axes[1]:
        ax.set_xlabel("time in trial (s)")
    axes[0, 0].legend()
    fig.suptitle(f"Input spike rate ({RATE_BIN_MS} ms bins, mean ± sd over recordings)")
    fig.tight_layout()
    fig.savefig(args.out / "event_rate.png", dpi=150)
    plt.close(fig)

    # share of ON spikes
    fig, ax = plt.subplots(figsize=(8, 4))
    for c, color in zip(args.classes, COLORS):
        on, off = rate[members[c], 1, 0], rate[members[c], 0, 0]
        share = on.sum(axis=0) / np.maximum((on + off).sum(axis=0), 1e-12)
        ax.plot(times, share, color=color, label=names[c])
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("time in trial (s)")
    ax.set_ylabel("ON / (ON + OFF)")
    ax.set_title("Share of ON spikes (pooled over recordings)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "on_fraction.png", dpi=150)
    plt.close(fig)

    # where the spikes are, per 1 s window
    windows = [(s, s + WINDOW_MS) for s in range(0, CROP_MS, WINDOW_MS)] + [(0, CROP_MS)]
    maps = {c: np.array([np.mean([density(tables[i], a, b) for i in members[c]], axis=0)
                         for a, b in windows]) for c in args.classes}
    vmax = max(m[:-1].max() for m in maps.values())
    extra = len(args.classes) >= 2
    fig, axes = plt.subplots(len(args.classes), len(windows) + extra,
                             figsize=(2.6 * (len(windows) + extra), 2.6 * len(args.classes)),
                             squeeze=False)
    for row, c in enumerate(args.classes):
        for col, (a, b) in enumerate(windows):
            ax = axes[row, col]
            whole = col == len(windows) - 1
            ax.imshow(maps[c][col], cmap="magma", vmin=0,
                      vmax=maps[c][col].max() if whole else vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title("whole trial" if whole else f"{a / 1000:g}-{b / 1000:g} s")
            if col == 0:
                ax.set_ylabel(names[c])
    if extra:
        first, second = args.classes[:2]
        diff = maps[first][-1] / maps[first][-1].sum() - maps[second][-1] / maps[second][-1].sum()
        limit = np.abs(diff).max()
        ax = axes[0, -1]
        ax.imshow(diff, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"{names[first]}\nminus {names[second]}", fontsize=9)
        for ax in axes[:, -1]:
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in axes[1:, -1]:
            ax.axis("off")
    fig.suptitle("Mean input spikes per pixel (ON + OFF); 1 s windows share one colour scale")
    fig.tight_layout()
    fig.savefig(args.out / "density.png", dpi=150)
    plt.close(fig)

    # rhythm
    fig, ax = plt.subplots(figsize=(8, 4))
    for c, color in zip(args.classes, COLORS):
        ax.plot(freqs[band], power[members[c]][:, band].mean(axis=0), color=color, label=names[c])
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("share of rate power")
    ax.set_title(f"Spectrum of the input spike rate ({RHYTHM_BIN_MS} ms bins, mean over recordings)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "rhythm.png", dpi=150)
    plt.close(fig)

    # single recordings
    rng = np.random.default_rng(args.seed)
    fig, axes = plt.subplots(len(args.classes), EXAMPLES, figsize=(3.2 * EXAMPLES, 2.2 * len(args.classes)),
                             sharex=True, squeeze=False)
    for row, (c, color) in enumerate(zip(args.classes, COLORS)):
        picks = rng.choice(members[c], size=min(EXAMPLES, len(members[c])), replace=False)
        for col, i in enumerate(picks):
            ax = axes[row, col]
            ax.plot(times, rate[i, 1, 0], color=color, lw=0.9, label="ON")
            ax.plot(times, rate[i, 0, 0], color="grey", lw=0.9, label="OFF")
            ax.set_title(f"{names[c]}, subject {users[i]}", fontsize=8)
        axes[row, 0].set_ylabel("spikes / s")
    axes[0, 0].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(args.out / "examples.png", dpi=150)
    plt.close(fig)

    # one row per class
    rows = ["class                 n  spikes/rec  ON share  active px  centre share  "
            "peak Hz (median)  spread x  spread y"]
    for c in range(NUM_CLASSES):
        idx = members[c]
        total = rate[idx, :, 0].sum(axis=(1, 2)) * RATE_BIN_MS / 1000.0
        centre = rate[idx, :, 1].sum(axis=(1, 2)) * RATE_BIN_MS / 1000.0
        on = rate[idx, 1, 0].sum(axis=1) * RATE_BIN_MS / 1000.0
        active = [len(np.unique(tables[i][1] + WIDTH * tables[i][2])) for i in idx]
        spread_x = [tables[i][1].std() for i in idx]
        spread_y = [tables[i][2].std() for i in idx]
        peak = freqs[band][power[idx][:, band].argmax(axis=1)]
        rows.append(f"{names[c]:<18} {len(idx):4d}  {total.mean():10.0f}  {np.mean(on / total):8.2f}  "
                    f"{np.mean(active):9.0f}  {np.mean(centre / total):12.2f}  {np.median(peak):16.2f}  "
                    f"{np.mean(spread_x):8.1f}  {np.mean(spread_y):8.1f}")
    text = "\n".join(rows)
    (args.out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"Figures in {args.out}")


if __name__ == "__main__":
    main()
