"""Label-free input preparation for the final EventProp ensemble."""

import sys

from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import networks as net

from ml_genn.utils.data import (
    PreprocessedSpikes,
    calc_max_spikes,
)

from data import augment_spikes

from features import (
    extract_features,
    input_layout,
    encode,
    ENCODING_SEED,
    PREFIX,
)

from fusion import GRID2


class FixedShift:
    """Apply the fixed translation used in Grid2 validation."""

    def __init__(self, dx, dy):

        self.xy = (dx, dy)

    def uniform(self, low, high, size=None):

        if size == 2:
            return self.xy

        if size is None and low == high:
            return low

        raise ValueError(
            "Unexpected spatial transformation"
        )


def validate_raw_inputs(recording_ids, spikes, lengths):

    ids = tuple(str(item) for item in recording_ids)

    if not ids:
        raise ValueError("Empty recording batch")

    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate recording identity")

    if len(spikes) != len(ids):
        raise ValueError("Incorrect spike batch length")

    lengths = np.asarray(lengths)

    if lengths.shape != (len(ids),):
        raise ValueError("Invalid duration array")

    expected_size = int(
        np.prod(net.SHAPES["regup"])
    )

    for name, sample, length in zip(
        ids, spikes, lengths, strict=True
    ):

        if not np.isfinite(length):
            raise ValueError(f"Invalid duration {name}")

        if (
            length != int(length)
            or length <= 0
            or length > net.TIMESTEPS["regup"]
        ):
            raise ValueError(
                f"Unsupported recording duration {name}: {length}"
            )

        end = np.asarray(sample.end_spikes)

        times = np.asarray(sample.spike_times)

        if (
            end.shape != (expected_size,)
            or not np.issubdtype(end.dtype, np.integer)
            or end[0] < 0
            or np.any(end[1:] < end[:-1])
            or times.ndim != 1
            or len(times) == 0
            or int(end[-1]) != len(times)
        ):
            raise ValueError(
                f"Invalid spike layout {name}"
            )

        if (
            not np.isfinite(times).all()
            or times.min() < 0
            or times.max() >= length
            or np.any(times != np.floor(times))
        ):
            raise ValueError(
                f"Invalid spike timing {name}"
            )

        counts = np.diff(
            end.astype(np.int64),
            prepend=0,
        ).reshape(34, 34, 2)

        if (
            counts[0].any()
            or counts[-1].any()
            or counts[:, 0].any()
            or counts[:, -1].any()
        ):
            raise ValueError(
                f"Non-silent input border {name}"
            )

    return ids


def encode_features(branch, counts):

    if branch not in ("spatial", "temporal"):
        raise ValueError(f"Unexpected branch {branch}")

    if ENCODING_SEED != 1:
        raise ValueError("Unexpected encoding seed")

    slots, shape, phase = input_layout(branch)

    if tuple(shape) != net.SHAPES[branch]:
        raise ValueError("Input shape mismatch")

    counts = np.asarray(counts)

    if (
        counts.ndim != 2
        or counts.dtype != np.uint8
        or counts.shape[1] != len(slots)
    ):
        raise ValueError("Invalid feature matrix")

    if branch == "temporal" and counts[:, :PREFIX].any():
        raise ValueError("Unexpected temporal prefix")

    size = int(np.prod(shape))

    result = []

    for row in counts:

        if int(row.sum()) == 0:
            raise ValueError(
                f"Empty {branch} feature representation"
            )

        end, times = encode(
            row,
            slots,
            size,
            phase,
        )

        if len(end) != size:
            raise ValueError("Invalid encoded input size")

        if len(times) != int(row.sum()):
            raise ValueError("Spike conservation failure")

        result.append(
            PreprocessedSpikes(end, times)
        )

    return result


def prepare_inputs(
    recording_ids,
    spikes,
    lengths,
    branches=None,
):
    """Build inference inputs without labels or archived counts."""

    ids = validate_raw_inputs(
        recording_ids,
        spikes,
        lengths,
    )

    if branches is None:
        branches = net.BRANCHES

    branches = tuple(branches)

    if (
        not branches
        or len(set(branches)) != len(branches)
        or not set(branches).issubset(net.BRANCHES)
    ):
        raise ValueError("Invalid branch selection")

    prepared = {}

    if "regup" in branches:
        prepared["regup"] = list(spikes)

    if "spatial" in branches or "temporal" in branches:

        spatial, temporal = extract_features(
            spikes,
            lengths,
        )

        if "spatial" in branches:

            prepared["spatial"] = encode_features(
                "spatial", spatial
            )

        if "temporal" in branches:

            prepared["temporal"] = encode_features(
                "temporal", temporal
            )

    for branch, samples in prepared.items():

        if len(samples) != len(ids):
            raise ValueError(
                f"Recording count mismatch {branch}"
            )

    return ids, prepared


def shift_regup(spikes, dx, dy):

    if (dx, dy) not in GRID2:
        raise ValueError(
            f"Unexpected Grid2 offset {(dx, dy)}"
        )

    if (dx, dy) == (0, 0):
        return spikes

    return augment_spikes(
        spikes,
        FixedShift(dx, dy),
        shift_px=2.0,
        zoom=(1.0, 1.0),
        rotate_deg=0.0,
    )


def inference_views(branch, spikes):
    """Generate one view at a time to limit host memory."""

    if branch not in net.BRANCHES:
        raise ValueError(f"Unexpected branch {branch}")

    if len(spikes) == 0:
        raise ValueError("Empty inference batch")

    yield (0, 0), spikes

    if branch == "regup":

        for dx, dy in GRID2:

            if (dx, dy) == (0, 0):
                continue

            yield (dx, dy), shift_regup(
                spikes,
                dx,
                dy,
            )


def inference_buffer(branch, spikes):
    """Allocate enough input capacity for a complete GPU batch."""

    if branch not in net.BRANCHES:
        raise ValueError(f"Unexpected branch {branch}")

    if len(spikes) == 0:
        raise ValueError("Empty inference batch")

    peak = int(calc_max_spikes(spikes))

    required = (
        net.model.INFERENCE_BATCH_SIZE * peak
    )

    return max(
        required,
        net.ARCHIVED_INPUT_BUFFERS[branch],
    )
