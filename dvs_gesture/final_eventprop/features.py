"""Spatial and temporal features for the selected EventProp ensemble."""

import sys

from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent / "mirror_tta"))

from motion_grid import (
    ARMS,
    PAIRS,
    frames_from_cache,
    motion_views,
    pair_bins,
    scaled_features,
)

from prepare_inputs import (
    DT,
    LAGS,
    MAX_COUNT,
    PREFIX,
    correlation,
)

from mirror_worker import (
    encode,
    make_layout,
    pair_layout,
)

from tta import MAP as MIRROR_LABELS


SPATIAL_DIM = 16640
TEMPORAL_DIM = 20528

SPATIAL_SHAPE = (4, 4, 3152)
TEMPORAL_SHAPE = (4, 4, 2368)

ENCODING_SEED = 1

I, J = np.triu_indices(128)

TRIANGLE = I * 128 + J

SCALE = np.where(
    I == J, 1.0, np.sqrt(2.0)
).astype(np.float32)


def nearby(a, b):
    """Return pairs within one fine-grid cell."""

    return (
        (np.abs(a // 16 - b // 16) <= 1)
        & (np.abs(a // 2 % 8 - b // 2 % 8) <= 1)
    )


def coarse(index):
    """Map 8x8x2 indices to 4x4x2 indices."""

    return (
        (index // 32 * 4 + index // 4 % 4) * 2
        + index % 2
    )


def build_geometry():
    """Construct feature layouts without using archived recordings."""

    a, b = np.indices(
        (128, 128), dtype=np.int64
    ).reshape(2, -1)

    local = nearby(a, b)
    distant = ~local

    codes = (
        coarse(a[distant]) * 32
        + coarse(b[distant])
    )

    groups, inverse = np.unique(
        codes, return_inverse=True
    )

    inverse = inverse.reshape(-1)

    assert local.sum() == 1936
    assert len(groups) == 960

    bins = np.empty(len(a), dtype=np.int64)

    bins[local] = np.arange(local.sum())
    bins[distant] = local.sum() + inverse

    reflection = np.arange(128).reshape(
        8, 8, 2
    )[:, ::-1, :].reshape(-1)

    _, first = np.unique(
        bins, return_index=True
    )

    permutation = bins[
        128 * reflection[a[first]]
        + reflection[b[first]]
    ]

    np.testing.assert_array_equal(
        permutation[permutation],
        np.arange(PAIRS)
    )

    np.testing.assert_array_equal(
        bins, pair_bins(permutation)
    )

    spatial_local = nearby(I, J)

    geometry = {
        "local_pair_i": I[spatial_local],
        "local_pair_j": J[spatial_local],
        "distant_pair_i": I[~spatial_local],
        "distant_pair_j": J[~spatial_local],
        "group_codes": groups[
            groups // 32 < groups % 32
        ],
    }

    assert len(geometry["group_codes"]) == 480

    spatial_slots, spatial_shape = make_layout(
        "full", geometry
    )

    prefix_slots, prefix_shape = make_layout(
        "compact", geometry
    )

    assert tuple(spatial_shape) == SPATIAL_SHAPE
    assert tuple(prefix_shape) == (4, 4, 352)

    lc, lh, ln = pair_layout(
        a[local], b[local], 8
    )

    dc, dh, dn = pair_layout(
        groups // 32, groups % 32, 4
    )

    cells = np.concatenate([lc, dc])
    channels = np.concatenate([lh, ln + dh])

    width = ln + dn
    old_depth = prefix_shape[2]
    depth = old_depth + 6 * width

    assert width == 336
    assert depth == TEMPORAL_SHAPE[2]

    prefix = (
        (prefix_slots // old_depth) * depth
        + prefix_slots % old_depth
    )

    blocks = [prefix]

    for block in range(6):

        blocks.append(
            cells * depth
            + old_depth
            + block * width
            + channels
        )

    temporal_slots = np.concatenate(
        blocks
    ).astype(np.int64)

    assert len(spatial_slots) == SPATIAL_DIM
    assert len(temporal_slots) == TEMPORAL_DIM

    for slots, shape in (
        (spatial_slots, SPATIAL_SHAPE),
        (temporal_slots, TEMPORAL_SHAPE),
    ):

        assert slots.min() >= 0
        assert slots.max() < np.prod(shape)
        assert len(np.unique(slots)) == len(slots)

    return bins, permutation, spatial_slots, temporal_slots


BINS, PERMUTATION, SPATIAL_SLOTS, TEMPORAL_SLOTS = (
    build_geometry()
)


def quantize(values):
    """Normalize each recording independently."""

    values = np.asarray(values, dtype=np.float32)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite features")

    if np.any(values < 0):
        raise ValueError("Negative unsigned features")

    denominator = np.maximum(
        np.linalg.norm(values, axis=1, keepdims=True),
        1e-12
    )

    return np.rint(
        MAX_COUNT * (values / denominator)
    ).astype(np.uint8)


def extract_features(spikes, lengths):
    """Return full spatial and Center Scale temporal count matrices."""

    n = len(spikes)

    if n == 0 or len(lengths) != n:
        raise ValueError("Invalid recording batch")

    means = np.empty((n, 128), dtype=np.float32)

    # Preserve the column-major triangle layout of the
    # original NumPy spatial feature calculation.
    upper = np.zeros(
        (max(n, 2), len(TRIANGLE)),
        dtype=np.float32,
        order="F",
    )

    temporal = np.zeros(
        (n, TEMPORAL_DIM), dtype=np.uint8
    )

    for k, (spike, length) in enumerate(
        zip(spikes, lengths, strict=True)
    ):

        frames = frames_from_cache(
            spike.end_spikes,
            spike.spike_times,
            length
        )

        views = motion_views(frames)

        hard = next(views)

        x = np.sqrt(
            np.ascontiguousarray(
                hard, dtype=np.float32
            )
        )

        means[k] = x.mean(axis=0)
        x -= means[k]

        spatial_correlation = correlation(x, 0)

        upper[k] = (
            spatial_correlation[TRIANGLE] * SCALE
        )

        transformed = dict(
            zip(ARMS, views, strict=True)
        )

        center_scale = transformed["center_scale"]

        raw = scaled_features(
            center_scale, BINS
        )

        temporal[k, PREFIX:] = np.rint(
            raw
        ).astype(np.uint8).reshape(-1)

    signed = np.asfortranarray(
        np.concatenate(
            [
                np.maximum(upper, 0),
                np.maximum(-upper, 0),
            ],
            axis=1,
        )
    )

    spatial = np.concatenate(
        [
            quantize(means),
            quantize(signed)[:n],
        ],
        axis=1,
    )

    assert spatial.shape == (n, SPATIAL_DIM)
    assert temporal.shape == (n, TEMPORAL_DIM)

    assert spatial.max() <= MAX_COUNT
    assert temporal.max() <= MAX_COUNT
    assert not temporal[:, :PREFIX].any()

    return spatial, temporal


def mirror_temporal(temporal):
    """Reflect quantized temporal features for training augmentation."""

    if (
        temporal.ndim != 2
        or temporal.shape[1] != TEMPORAL_DIM
        or temporal.dtype != np.uint8
        or temporal[:, :PREFIX].any()
    ):
        raise ValueError("Invalid temporal input")

    n = len(temporal)

    blocks = temporal[:, PREFIX:].reshape(
        n, 6, PAIRS
    )

    reflected = np.zeros_like(temporal)

    reflected[:, PREFIX:] = np.take(
        blocks,
        PERMUTATION,
        axis=2
    ).reshape(n, -1)

    np.testing.assert_array_equal(
        temporal.sum(axis=1),
        reflected.sum(axis=1)
    )

    return reflected


def input_layout(branch):
    """Return feature slots, input shape and fixed encoding phase."""

    if branch == "spatial":
        slots, shape = SPATIAL_SLOTS, SPATIAL_SHAPE

    elif branch == "temporal":
        slots, shape = TEMPORAL_SLOTS, TEMPORAL_SHAPE

    else:
        raise ValueError(f"Unknown branch {branch}")

    phase = np.random.default_rng(
        ENCODING_SEED
    ).random(int(np.prod(shape)))

    return slots, shape, phase
