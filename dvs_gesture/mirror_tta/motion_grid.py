"""Per-recording spatial controls for the ordered temporal count representation."""
import numpy as np

from prepare_inputs import DT, LAGS, MAX_COUNT, correlation

# Same time bins, polarities, lags and feature order for all four arms.
ARMS = ("soft", "center", "scale", "center_scale")
PAIRS = 2896
TARGET_SPAN = 20.0
GRID_CENTER = 15.5


def pair_bins(permutation):
    """Keep nearby directed pairs separate and pool distant pairs by coarse cell."""
    a, b = np.indices((128, 128)).reshape(2, -1)
    near = (np.abs(a // 16 - b // 16) <= 1) & (np.abs(a // 2 % 8 - b // 2 % 8) <= 1)

    def coarse(i):
        return ((i // 32) * 4 + (i // 4 % 4)) * 2 + i % 2

    codes = 32 * coarse(a[~near]) + coarse(b[~near])
    groups, inverse = np.unique(codes, return_inverse=True)
    assert near.sum() == 1936 and len(groups) == 960
    bins = np.empty(len(a), dtype=np.int64)
    bins[near] = np.arange(near.sum())
    bins[~near] = near.sum() + inverse.reshape(-1)

    # Check the exact same orientation and pair order as the archived encoder.
    flip = np.arange(128).reshape(8, 8, 2)[:, ::-1].ravel()
    np.testing.assert_array_equal(np.sort(permutation), np.arange(PAIRS))
    np.testing.assert_array_equal(bins[128 * flip[a] + flip[b]], permutation[bins])
    return bins


def frames_from_cache(end, times, length):
    """Recover time, polarity, y, x counts from the 34x34 input with its silent border."""
    counts = np.diff(end.astype(np.int64), prepend=0)
    assert counts.size == 34 * 34 * 2 and counts.min() >= 0
    assert counts.sum() == len(times) > 0
    assert np.isfinite(times).all() and times.min() >= 0 and times.max() < length
    ids = np.repeat(np.arange(len(counts)), counts)
    y, x = ids // 68 - 1, ids // 2 % 34 - 1
    assert min(x.min(), y.min()) >= 0 and max(x.max(), y.max()) < 32
    n = (int(length) + DT - 1) // DT
    assert n > max(LAGS)
    t = (times.astype(np.float64) // DT).astype(np.int64)
    indices = ((t * 2 + ids % 2) * 32 + y) * 32 + x
    return np.bincount(indices, minlength=n * 2048).reshape(n, 2, 32, 32)


def extent(marginal):
    """Bounds after trimming the same 5% of event mass from both ends of one axis."""
    cumulative = np.cumsum(marginal)
    total = int(cumulative[-1])
    trim = total // 20
    lo, hi = np.searchsorted(cumulative, [trim, total - 1 - trim], side="right")
    return (lo + hi) / 2.0, hi - lo + 1


def projection(center, shift, scale):
    # Move the recording as a whole. Outlying events go to the edge cell.
    destination = GRID_CENTER if shift else center
    position = (np.arange(32) - center) * scale + destination
    grid = np.clip((position + 0.5) / 4 - 0.5, 0.0, 7.0)
    weights = np.maximum(1.0 - np.abs(grid[:, None] - np.arange(8)), 0.0)
    np.testing.assert_allclose(weights.sum(1), 1.0, rtol=0, atol=1e-12)
    return weights


def motion_views(frames):
    """All transforms depend on this recording only and are constant over time."""
    mass = frames.sum(axis=(0, 1))
    cx, width = extent(mass.sum(axis=0))
    cy, height = extent(mass.sum(axis=1))
    factor = np.clip(TARGET_SPAN / max(width, height), 2 / 3, 1.5)
    totals = frames.sum(axis=(2, 3))
    # The first view reproduces the original hard cell boundaries.
    hard = frames.reshape(len(frames), 2, 8, 4, 8, 4).sum(axis=(3, 5))
    yield hard.transpose(0, 2, 3, 1).reshape(len(frames), 128)

    frames = frames.astype(np.float64)
    for arm in ARMS:
        shift = arm in ("center", "center_scale")
        scale = factor if arm in ("scale", "center_scale") else 1.0
        wx = projection(cx, shift, scale)
        wy = projection(cy, shift, scale)
        cells = wy.T @ frames @ wx
        np.testing.assert_allclose(cells.sum(axis=(2, 3)), totals, rtol=1e-10, atol=1e-10)
        yield np.ascontiguousarray(cells.transpose(0, 2, 3, 1)).reshape(len(frames), 128)


def scaled_features(view, bins):
    """Return pre-rounding spike counts with the original local and distant pooling."""
    x = np.sqrt(view.astype(np.float32))
    x -= x.mean(axis=0)
    result = np.empty((len(LAGS), 2 * PAIRS), dtype=np.float64)
    for j, lag in enumerate(LAGS):
        r = correlation(x, lag).astype(np.float64)
        pools = [np.sqrt(np.bincount(bins, weights=np.maximum(sign * r, 0.0) ** 2,
                                     minlength=PAIRS)) for sign in (1.0, -1.0)]
        vector = np.concatenate(pools)
        result[j] = MAX_COUNT * vector / max(np.linalg.norm(vector), 1e-12)
    assert np.isfinite(result).all()
    return np.clip(result, 0, MAX_COUNT)


def check_geometry():
    """Synthetic translation, reflection, polarity and scale checks with no recordings."""
    frames = np.zeros((12, 2, 32, 32), dtype=np.int64)
    frames[:7, 0, 10, 7] = 3
    frames[5:, 1, 21, 20] = 5
    frames[2:9, 0, 14, 18] = 1
    original = list(motion_views(frames))
    moved = list(motion_views(np.roll(frames, 3, axis=-1)))
    mirrored = list(motion_views(frames[..., ::-1]))
    assert len(original) == 1 + len(ARMS)
    assert not np.allclose(original[1], moved[1])
    assert not np.allclose(original[1], original[3])
    for i in (2, 4):
        np.testing.assert_allclose(original[i], moved[i], atol=1e-12)
    for x, m in zip(original, mirrored):
        expected = x.reshape(-1, 8, 8, 2)[:, :, ::-1, :].reshape(-1, 128)
        np.testing.assert_allclose(m, expected, atol=1e-12)
