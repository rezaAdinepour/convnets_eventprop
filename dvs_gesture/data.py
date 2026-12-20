import contextlib
import hashlib
import inspect
import os
import sys
from pathlib import Path

import numpy as np
from ml_genn.utils.data import PreprocessedSpikes, preprocess_tonic_spikes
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

ENCODINGS = ("occupancy", "evdownsampling")

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DVS_GESTURE_DATA", ROOT / "data"))
CACHE_DIR = Path(os.environ.get("DVS_GESTURE_CACHE", ROOT / "cache"))
RESULTS_DIR = Path(os.environ.get("DVS_GESTURE_RESULTS", ROOT / "results"))

# EvDownsampling settings from the authors' test_script_genn.py
EVDOWNSAMPLING_REPO = ROOT / "third_party" / "evdownsampling"
EVDOWNSAMPLING_PARAMS = (420.0, 16.0, 1.2)  # tau_theta (ms), tau_accumulator (ms), beta


def load_dataset(data_root: Path, train: bool):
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


def crop_events(events, crop_ms):
    """Keep the first crop_ms ms of real time, starting at the first event."""
    return events[events["t"] < events["t"][0] + crop_ms * 1000]


def encode_recordings(dataset, indices, encoding, description="Encoding", cache_dir=None,
                      crop_ms=None, evd_params=EVDOWNSAMPLING_PARAMS):
    """Spikes, labels and lengths (ms) of the recordings, cached in cache_dir if given."""
    evd_params = tuple(float(p) for p in evd_params)
    if cache_dir is not None:
        key = _cache_key(dataset, indices, encoding, crop_ms, evd_params)
        length = f"crop{crop_ms}" if crop_ms is not None else "full"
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
        s, num_bins = encode_gesture(events, encoding, None, downsampler)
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


def _cache_key(dataset, indices, encoding, crop_ms, evd_params):
    # the key covers the source of the encoding functions, so changing them re-encodes. The None
    # stands for the trial_ms of encode_gesture, which is never used here.
    key = hashlib.sha256()
    key.update(repr((encoding, None, DENOISE_US, SPATIAL_FACTOR, BORDER, INPUT_SHAPE,
                     [str(dataset.data[i]) for i in indices])).encode())
    key.update(inspect.getsource(encode_gesture).encode())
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


def augment_spikes(spikes, rng, shift_px=0.0, zoom=(1.0, 1.0), rotate_deg=0.0):
    """Random shift, zoom and rotation of each recording.

    Every output pixel takes the spikes of its nearest source pixel, so no input neuron fires
    more often than before. Draws from rng in a fixed order (shift, zoom, angle per recording).
    """
    width, height, channels = INPUT_SHAPE
    inner = SENSOR_SIZE // SPATIAL_FACTOR
    centre = (inner - 1) / 2
    grid_y, grid_x = np.meshgrid(np.arange(inner), np.arange(inner), indexing="ij")
    dest_pixel = ((grid_y + BORDER) * width + grid_x + BORDER).ravel()
    u_base, v_base = (grid_x - centre).ravel(), (grid_y - centre).ravel()
    augmented = []
    for s in spikes:
        dx, dy = rng.uniform(-shift_px, shift_px, 2)
        factor = rng.uniform(*zoom)
        angle = np.deg2rad(rng.uniform(-rotate_deg, rotate_deg))
        u, v = u_base - dx, v_base - dy
        src_x = np.rint((np.cos(angle) * u + np.sin(angle) * v) / factor + centre).astype(int)
        src_y = np.rint((-np.sin(angle) * u + np.cos(angle) * v) / factor + centre).astype(int)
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


def augmentation_growth(zoom, rotate_deg):
    """Bound on how much augmentation can multiply the spikes of a recording."""
    return 1 if zoom[1] <= 1.0 and rotate_deg == 0.0 else 4
