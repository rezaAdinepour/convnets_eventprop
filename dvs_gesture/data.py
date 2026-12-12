import contextlib
import hashlib
import inspect
import os
import sys
from pathlib import Path

import numpy as np
from ml_genn.utils.data import PreprocessedSpikes, preprocess_spikes, preprocess_tonic_spikes
from tonic import transforms
from tonic.datasets import DVSGesture
from tqdm import tqdm

VALIDATION_SUBJECTS = (21, 22, 23)
NUM_CLASSES = 11
BIN_MS = 1

# 128x128 -> 32x32, plus a silent 1 px border
SENSOR_SIZE = 128
SPATIAL_FACTOR = 4
BORDER = 1
INPUT_SHAPE = (SENSOR_SIZE // SPATIAL_FACTOR + 2 * BORDER,
               SENSOR_SIZE // SPATIAL_FACTOR + 2 * BORDER, 2)
DENOISE_US = 10_000

ENCODINGS = ("occupancy", "evdownsampling", "counts")
COUNT_LEVELS = 4


def input_channels(encoding, count_levels=COUNT_LEVELS):
    return 2 * count_levels if encoding == "counts" else 2

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DVS_GESTURE_DATA", ROOT / "data"))
CACHE_DIR = Path(os.environ.get("DVS_GESTURE_CACHE", ROOT / "cache"))
RESULTS_DIR = Path(os.environ.get("DVS_GESTURE_RESULTS", ROOT / "results"))

# from the authors' test_script_genn.py
EVDOWNSAMPLING_REPO = ROOT / "third_party" / "evdownsampling"
TAU_THETA_MS = 420.0
TAU_ACCUMULATOR_MS = 16.0
BETA = 1.2
EVDOWNSAMPLING_PARAMS = (TAU_THETA_MS, TAU_ACCUMULATOR_MS, BETA)


def load_dataset(data_root: Path, train: bool):
    folder = data_root / "DVSGesture" / ("ibmGestureTrain" if train else "ibmGestureTest")
    if not folder.is_dir():
        print(f"{folder} not found, downloading DVS Gesture to {data_root}")
    try:
        return DVSGesture(save_to=str(data_root), train=train)
    except Exception as error:
        # figshare often answers scripts with a bot check
        raise RuntimeError(f"Could not download DVS Gesture: {error}. Download "
                           f"{DVSGesture.train_filename} and {DVSGesture.test_filename} in a "
                           f"browser (see README) into {data_root / 'DVSGesture'}") from error


def split_train_validation(dataset, subjects=VALIDATION_SUBJECTS):
    missing = set(subjects) - set(dataset.users)
    if missing:
        raise ValueError(f"No training recordings of subjects {sorted(missing)}")
    order = sorted(range(len(dataset)), key=lambda i: dataset.data[i])
    train = [i for i in order if dataset.users[i] not in subjects]
    validation = [i for i in order if dataset.users[i] in subjects]
    return train, validation


def create_downsampler(build_dir, evd_params=EVDOWNSAMPLING_PARAMS):
    if str(EVDOWNSAMPLING_REPO) not in sys.path:
        sys.path.append(str(EVDOWNSAMPLING_REPO))
    from event_downsampling_genn import EventDownsampleGeNN

    tau_theta, tau_accumulator, beta = evd_params
    build_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.chdir(build_dir):
        return EventDownsampleGeNN(sensor_size=(SENSOR_SIZE, SENSOR_SIZE, 2),
                                   target_size=(SENSOR_SIZE // SPATIAL_FACTOR,) * 2,
                                   dt=BIN_MS, tau_theta=tau_theta,
                                   tau_accumulator=tau_accumulator, beta=beta)


def evdownsampling_events(downsampler, events, num_bins):
    """Run full-resolution events (times in us from 0) through the GeNN downsampler."""
    for pop, names in ((downsampler.neurons, ("V", "Theta0", "Theta1", "LastSpikePol")),
                       (downsampler.current_source, ("magnitude",))):
        for name in names:
            pop.vars[name].view[:] = 0
            pop.vars[name].push_to_device()

    offset = downsampler.model.timestep
    events = events.copy()
    events["t"] = events["t"] // (BIN_MS * 1000) + offset
    edges = np.searchsorted(events["t"], offset + np.arange(num_bins + 1))
    output = np.concatenate([
        downsampler.process_events(events[edges[b]:edges[b + 1]], iteration=offset + b)
        for b in range(num_bins)])
    output["t"] -= offset
    return output


def encode_gesture(events, encoding, trial_ms=None, downsampler=None):
    """Return (spikes, num_bins) for one complete recording.

    occupancy:       one spike per (pixel, polarity, 1 ms bin) that has at least
                     one event (ml_genn's preprocess_tonic_spikes histogram).
    evdownsampling:  the authors' GeNN EvDownsampling (needs downsampler).

    trial_ms=None keeps real time. Otherwise the whole recording is linearly
    compressed (or stretched) into exactly trial_ms ms.
    """
    events = transforms.Denoise(filter_time=DENOISE_US)(events)
    if len(events) == 0:
        raise ValueError("Recording is empty after denoising")

    bin_us = BIN_MS * 1000
    t0 = int(events["t"][0])
    if trial_ms is None:
        num_bins = max(1, (int(events["t"][-1]) - t0) // bin_us)
        events = events[events["t"] < t0 + num_bins * bin_us]
        events["t"] -= t0
    else:
        num_bins = int(trial_ms) // BIN_MS
        duration_us = int(events["t"][-1]) - t0 + 1
        events["t"] = (events["t"] - t0) * (num_bins * bin_us) // duration_us

    if encoding == "occupancy":
        events = transforms.Downsample(spatial_factor=1 / SPATIAL_FACTOR)(events)
        time_scale, histogram = 1.0 / 1000.0, dict(dt=BIN_MS, histogram_thresh=1)
    elif encoding == "evdownsampling":
        events = evdownsampling_events(downsampler, events, num_bins)
        time_scale, histogram = 1.0, {}
    else:
        raise ValueError(f"Unknown encoding {encoding!r}")
    events["x"] += BORDER
    events["y"] += BORDER
    spikes = preprocess_tonic_spikes(events, events.dtype.names, INPUT_SHAPE,
                                     time_scale=time_scale, **histogram)
    return spikes, num_bins


def encode_counts(events, levels):
    """Return (spikes, num_bins): thermometer-coded event counts in real time.

    Events are denoised and downsampled as for occupancy. Channel p * levels + k of a
    pixel spikes in every 1 ms bin with more than k events of polarity p, so channels
    k = 0 are the occupancy encoding.
    """
    events = transforms.Denoise(filter_time=DENOISE_US)(events)
    if len(events) == 0:
        raise ValueError("Recording is empty after denoising")
    bin_us = BIN_MS * 1000
    t0 = int(events["t"][0])
    num_bins = max(1, (int(events["t"][-1]) - t0) // bin_us)
    events = events[events["t"] < t0 + num_bins * bin_us]
    events = transforms.Downsample(spatial_factor=1 / SPATIAL_FACTOR)(events)

    width, height, _ = INPUT_SHAPE
    pixel = ((events["y"].astype(np.int64) + BORDER) * width
             + events["x"].astype(np.int64) + BORDER)
    cell = ((pixel * 2 + events["p"].astype(np.int64)) * num_bins
            + (events["t"].astype(np.int64) - t0) // bin_us)
    cells, counts = np.unique(cell, return_counts=True)
    channel, bins = np.divmod(cells, num_bins)
    pixel, polarity = np.divmod(channel, 2)
    level = np.minimum(counts, levels)
    first = np.cumsum(level) - level
    ids = (np.repeat(pixel * 2 * levels + polarity * levels, level)
           + np.arange(level.sum()) - np.repeat(first, level))
    times = np.repeat(bins * BIN_MS, level).astype(float)
    return preprocess_spikes(times, ids, width * height * 2 * levels), num_bins


def count_level_spikes(spikes, levels):
    total = sum(np.diff(s.end_spikes, prepend=0) for s in spikes)
    return total.reshape(-1, levels).sum(axis=0)


def crop_events(events, crop_ms):
    """Keep the first crop_ms ms of real time, starting at the first event."""
    return events[events["t"] < events["t"][0] + crop_ms * 1000]


def encode_recordings(dataset, indices, encoding, description="Encoding", trial_ms=None,
                      cache_dir=None, crop_ms=None, evd_params=EVDOWNSAMPLING_PARAMS,
                      count_levels=COUNT_LEVELS):
    if trial_ms is not None and crop_ms is not None:
        raise ValueError("Use either trial_ms or crop_ms, not both")
    if encoding == "counts" and trial_ms is not None:
        raise ValueError("The counts encoding keeps real time; use crop_ms, not trial_ms")
    evd_params = tuple(float(p) for p in evd_params)
    if cache_dir is not None:
        key = _cache_key(dataset, indices, encoding, trial_ms, crop_ms, evd_params,
                         count_levels)
        length = f"crop{crop_ms}" if crop_ms is not None else (trial_ms or "full")
        cache_file = Path(cache_dir) / f"{encoding}_{length}_{key}.npz"
        if cache_file.exists():
            print(f"{description}: loaded from {cache_file}")
            return _load_cache(cache_file)

    downsampler = None
    if encoding == "evdownsampling":
        downsampler = create_downsampler(Path(cache_dir or ".").resolve() / "evdownsampling_genn",
                                         evd_params)

    spikes, labels, lengths = [], [], []
    for i in tqdm(indices, desc=description, unit="recording"):
        events, label = dataset[i]
        if crop_ms is not None:
            events = crop_events(events, crop_ms)
        if encoding == "counts":
            s, num_bins = encode_counts(events, count_levels)
        else:
            s, num_bins = encode_gesture(events, encoding, trial_ms, downsampler)
        spikes.append(s)
        labels.append(label)
        lengths.append(num_bins)
    labels, lengths = np.array(labels), np.array(lengths)
    if downsampler is not None:
        downsampler.model.unload()

    if cache_dir is not None:
        _save_cache(cache_file, spikes, labels, lengths)
        print(f"{description}: saved to {cache_file}")
    return spikes, labels, lengths


def _cache_key(dataset, indices, encoding, trial_ms, crop_ms, evd_params, count_levels):
    key = hashlib.sha256()
    key.update(repr((encoding, trial_ms, DENOISE_US, SPATIAL_FACTOR, BORDER, INPUT_SHAPE,
                     [str(dataset.data[i]) for i in indices])).encode())
    key.update(inspect.getsource(encode_gesture).encode())
    if encoding == "counts":
        key.update(repr(count_levels).encode())
        key.update(inspect.getsource(encode_counts).encode())
    if encoding == "evdownsampling":
        key.update(repr(evd_params).encode())
        key.update(inspect.getsource(evdownsampling_events).encode())
        key.update((EVDOWNSAMPLING_REPO / "event_downsampling_genn.py").read_bytes())
    if crop_ms is not None:
        key.update(repr(crop_ms).encode())
        key.update(inspect.getsource(crop_events).encode())
    return key.hexdigest()[:16]


def _save_cache(cache_file, spikes, labels, lengths):
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_file.with_suffix(".tmp.npz")
    np.savez(temporary, labels=labels, lengths=lengths,
             end_spikes=np.stack([s.end_spikes for s in spikes]),
             spike_counts=np.array([len(s.spike_times) for s in spikes]),
             spike_times=np.concatenate([s.spike_times for s in spikes]))
    os.replace(temporary, cache_file)


def _load_cache(cache_file):
    with np.load(cache_file) as cache:
        starts = np.concatenate(([0], np.cumsum(cache["spike_counts"])))
        times = cache["spike_times"]
        spikes = [PreprocessedSpikes(end, times[start:stop])
                  for end, start, stop in zip(cache["end_spikes"], starts[:-1], starts[1:])]
        return spikes, cache["labels"], cache["lengths"]


def max_spikes_per_neuron(spikes):
    return max(int(np.diff(s.end_spikes, prepend=0).max()) for s in spikes)


def augment_spikes(spikes, rng, shift_px=0.0, zoom=(1.0, 1.0), rotate_deg=0.0, aspects=None):
    # nearest source pixel, so no neuron fires more often than before
    # aspects: per recording, how much wider (> 1) or taller (< 1) it gets at the same area
    width, height, _ = INPUT_SHAPE
    channels = len(spikes[0].end_spikes) // (width * height)
    inner = SENSOR_SIZE // SPATIAL_FACTOR
    centre = (inner - 1) / 2
    grid_y, grid_x = np.meshgrid(np.arange(inner), np.arange(inner), indexing="ij")
    dest_pixel = ((grid_y + BORDER) * width + grid_x + BORDER).ravel()
    u_base, v_base = (grid_x - centre).ravel(), (grid_y - centre).ravel()
    augmented = []
    for s, aspect in zip(spikes, np.ones(len(spikes)) if aspects is None else aspects):
        dx, dy = rng.uniform(-shift_px, shift_px, 2)
        factor = rng.uniform(*zoom)
        wide = np.sqrt(aspect)
        angle = np.deg2rad(rng.uniform(-rotate_deg, rotate_deg))
        u, v = u_base - dx, v_base - dy
        src_x = np.rint((np.cos(angle) * u + np.sin(angle) * v) / (factor * wide)
                        + centre).astype(int)
        src_y = np.rint((-np.sin(angle) * u + np.cos(angle) * v) / (factor / wide)
                        + centre).astype(int)
        valid = (src_x >= 0) & (src_x < inner) & (src_y >= 0) & (src_y < inner)
        src_pixel = (src_y[valid] + BORDER) * width + src_x[valid] + BORDER

        source = np.full(width * height * channels, -1)
        for c in range(channels):
            source[dest_pixel[valid] * channels + c] = src_pixel * channels + c
        counts = np.diff(s.end_spikes, prepend=0)
        starts = s.end_spikes - counts
        has_source = source >= 0
        source = np.where(has_source, source, 0)
        new_counts = np.where(has_source, counts[source], 0)
        new_end = np.cumsum(new_counts)
        index = (np.arange(new_end[-1]) - np.repeat(new_end - new_counts, new_counts)
                 + np.repeat(starts[source], new_counts))
        augmented.append(PreprocessedSpikes(new_end, s.spike_times[index]))
    return augmented


# class of each gesture seen in a mirror: the hand waves swap, and an arm rotation becomes the
# opposite rotation of the other arm
MIRRORED_LABEL = np.array([0, 2, 1, 6, 5, 4, 3, 7, 8, 9, 10])


def mirror_spikes(spikes):
    """One recording with left and right of the image swapped."""
    width, height, _ = INPUT_SHAPE
    channels = len(spikes.end_spikes) // (width * height)
    ids = np.arange(len(spikes.end_spikes)).reshape(height, width, channels)
    source = ids[:, ::-1].ravel()
    counts = np.diff(spikes.end_spikes, prepend=0)
    starts = spikes.end_spikes - counts
    new_counts = counts[source]
    new_end = np.cumsum(new_counts)
    index = (np.arange(new_end[-1]) - np.repeat(new_end - new_counts, new_counts)
             + np.repeat(starts[source], new_counts))
    return PreprocessedSpikes(new_end, spikes.spike_times[index])


def _retimed(spikes, times, trial_ms):
    """The same spikes at other times (whole ms), sorted again within each neuron."""
    times = np.clip(np.rint(times), 0, trial_ms - 1)
    counts = np.diff(spikes.end_spikes, prepend=0)
    order = np.lexsort((times, np.repeat(np.arange(len(counts)), counts)))
    return PreprocessedSpikes(spikes.end_spikes, times[order].astype(spikes.spike_times.dtype))


def jitter_spikes(spikes, rng, sd_ms, trial_ms):
    """Move every spike on its own by a Gaussian step: same places and counts, blurred timing."""
    times = np.abs(spikes.spike_times + rng.normal(0.0, sd_ms, len(spikes.spike_times)))
    # reflected at both ends of the trial
    return _retimed(spikes, np.where(times >= trial_ms, 2 * trial_ms - times, times), trial_ms)


def shuffle_blocks(spikes, rng, block_ms, trial_ms):
    """Cut the trial into blocks and put them in random order: timing within a block is kept."""
    order = rng.permutation(trial_ms // block_ms)
    old = np.minimum(spikes.spike_times, trial_ms - 1)
    block = (old // block_ms).astype(int)
    times = (order[block] - block) * block_ms + old
    return _retimed(spikes, times, trial_ms)


def blend_spikes(spikes, labels, rng, fraction, trial_ms):
    # blend augmentation of Nowotny et al. (arXiv 2212.01232): a random fraction of the
    # recordings is replaced by a mix with another recording of the same class, moved onto its
    # centre of mass in x, y and time, keeping each spike of both with probability 0.5
    width, height, _ = INPUT_SHAPE
    channels = len(spikes[0].end_spikes) // (width * height)
    blended = list(spikes)
    for i in np.flatnonzero(rng.random(len(spikes)) < fraction):
        same = np.flatnonzero((labels == labels[i]) & (np.arange(len(labels)) != i))
        j = rng.choice(same)
        ids_a, t_a = spike_ids(spikes[i]), spikes[i].spike_times
        ids_b, t_b = spike_ids(spikes[j]), spikes[j].spike_times
        if len(t_a) == 0 or len(t_b) == 0:
            continue
        pixel_a, pixel_b = ids_a // channels, ids_b // channels
        dx = int(np.rint(np.mean(pixel_a % width) - np.mean(pixel_b % width)))
        dy = int(np.rint(np.mean(pixel_a // width) - np.mean(pixel_b // width)))
        dt = np.rint((np.mean(t_a) - np.mean(t_b)) / BIN_MS) * BIN_MS
        x, y, t = pixel_b % width + dx, pixel_b // width + dy, t_b + dt
        # the border stays silent
        inside = ((x >= BORDER) & (x < width - BORDER) & (y >= BORDER) & (y < height - BORDER)
                  & (t >= 0) & (t < trial_ms))
        keep_a = rng.random(len(t_a)) < 0.5
        keep_b = inside & (rng.random(len(t_b)) < 0.5)
        ids = np.concatenate((ids_a[keep_a],
                              ((y * width + x) * channels + ids_b % channels)[keep_b]))
        times = np.concatenate((t_a[keep_a], t[keep_b])).astype(t_a.dtype)
        # sorted per neuron, and at most one spike per neuron and time step
        order = np.lexsort((times, ids))
        ids, times = ids[order], times[order]
        steps = np.floor(times / BIN_MS)
        first = np.ones(len(ids), dtype=bool)
        first[1:] = (ids[1:] != ids[:-1]) | (steps[1:] != steps[:-1])
        ends = np.cumsum(np.bincount(ids[first], minlength=len(spikes[i].end_spikes)))
        blended[i] = PreprocessedSpikes(ends, times[first])
    return blended


def spike_ids(spikes):
    return np.repeat(np.arange(len(spikes.end_spikes)), np.diff(spikes.end_spikes, prepend=0))


def augmentation_growth(zoom, rotate_deg, aspect=1.0):
    return 1 if zoom[1] <= 1.0 and rotate_deg == 0.0 and aspect == 1.0 else 4


def crop_window(spikes, start_ms, window_ms, factor=1.0):
    # spikes in [start, start + window / factor), moved to 0 and stretched by factor
    counts = np.diff(spikes.end_spikes, prepend=0)
    times = (spikes.spike_times - start_ms) * factor
    keep = (times >= 0) & (times < window_ms)
    ids = np.repeat(np.arange(len(counts)), counts)
    new_counts = np.bincount(ids[keep], minlength=len(counts))
    return PreprocessedSpikes(np.cumsum(new_counts), times[keep])


def random_windows(spikes, lengths, window_ms, rng, stretch=(1.0, 1.0)):
    windows = []
    for s, length in zip(spikes, lengths):
        factor = rng.uniform(*stretch)
        start = rng.uniform(0.0, max(0.0, length - window_ms / factor))
        windows.append(crop_window(s, start, window_ms, factor))
    return windows


def window_starts(length, window_ms, stride_ms, count):
    return [k * stride_ms for k in range(count) if k == 0 or k * stride_ms + window_ms <= length]


def max_window_spikes(spikes, span_ms):
    # most spikes any recording has within span_ms
    best = 0
    for s in spikes:
        t = np.sort(s.spike_times)
        if len(t):
            best = max(best, int((np.searchsorted(t, t + span_ms) - np.arange(len(t))).max()))
    return best


def peak_window_spikes(spikes, span_ms):
    # most spikes one input neuron fires within span_ms
    best = 0
    for s in spikes:
        counts = np.diff(s.end_spikes, prepend=0)
        starts = s.end_spikes - counts
        for n in np.argsort(counts)[::-1]:
            if counts[n] <= best:
                break
            t = s.spike_times[starts[n]:s.end_spikes[n]]
            best = max(best, int((np.searchsorted(t, t + span_ms) - np.arange(len(t))).max()))
    return best
