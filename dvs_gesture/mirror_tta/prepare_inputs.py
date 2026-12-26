"""Recover the exact mirrored inputs from the original ordered count archive."""
import argparse
from pathlib import Path

import numpy as np

import mirror_worker as worker
from tta import MAP as MIRROR, TAGS, section

DT = 20
LAGS = (1, 4, 8)
MAX_COUNT = 63
PREFIX = 3152


# Original event-cache feature extraction for provenance. Replaying the frozen
# experiment uses its quantized counts to avoid round-off near a half integer.
def correlation(x, lag):

    if lag == 0:
        c = (x.T @ x) / len(x)
    else:
        c = (
            x[:-lag].T @ x[lag:]
        ) / (len(x) - lag)

    return (
        np.sign(c) * np.sqrt(np.abs(c))
    ).ravel().astype(np.float32)


def features(end, times, length, rng):

    end = end.astype(np.int64)

    counts = np.diff(end, prepend=0)

    assert np.all(counts >= 0)
    assert int(counts.sum()) == len(times)

    ids = np.repeat(
        np.arange(34 * 34 * 2, dtype=np.int32),
        counts
    )

    px = (ids // 2) % 34 - 1
    py = ids // (34 * 2) - 1
    polarity = ids % 2

    assert np.all((px >= 0) & (px < 32))
    assert np.all((py >= 0) & (py < 32))

    t = times.astype(np.float64)

    assert np.isfinite(t).all()
    assert t.min() >= 0
    assert t.max() < int(length)

    n = (int(length) + DT - 1) // DT

    assert n > max(LAGS)

    time_bin = (t // DT).astype(np.int64)

    # 8 x 8 spatial regions, two polarities
    region = (py // 4) * 8 + (px // 4)
    feature_id = region * 2 + polarity

    values = np.bincount(
        time_bin * 128 + feature_id,
        minlength=n * 128
    ).reshape(n, 128)

    assert int(values.sum()) == len(times)

    x = np.sqrt(
        values.astype(np.float32)
    )

    mean = x.mean(axis=0)

    x = x - mean

    shuffled = x[rng.permutation(n)]

    # Check that shuffling preserves frame information.
    np.testing.assert_allclose(
        x.astype(np.float64).sum(axis=0),
        shuffled.astype(np.float64).sum(axis=0),
        atol=1e-8
    )

    result = [
        mean,
        correlation(x, 0)
    ]

    result.extend(
        correlation(x, lag)
        for lag in LAGS
    )

    result.extend(
        correlation(shuffled, lag)
        for lag in LAGS
    )

    return result


def prepare(counts, references, destination):
    with np.load(counts, allow_pickle=False) as z:
        original = z["ordered"]
        y, paths, folds, subjects = z["y"], z["paths"], z["fold"], z["subjects"]
        slots, phase = z["slots"], z["phase"]
        shape = tuple(map(int, z["input_shape"]))
        np.testing.assert_array_equal(z["lag_ms"], [20, 80, 160])
        assert int(z["max_count"]) == MAX_COUNT
    assert original.shape == (1077, 20528)
    assert shape == (4, 4, 2368)
    assert len(set(paths)) == 1077
    size = int(np.prod(shape))
    np.testing.assert_array_equal(phase, np.random.default_rng(1).random(size))

    # The frozen spatial and temporal comparisons stay outside the repository.
    reference_files = []
    for f, tag in enumerate(TAGS):
        path = references / f"reference_{tag}.npz"
        mask = folds == f
        assert set(subjects[mask]).isdisjoint(subjects[~mask])
        with np.load(path, allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref["paths"], paths[mask])
            np.testing.assert_array_equal(ref["y"], y[mask])
            np.testing.assert_array_equal(ref["subjects"], subjects[mask])
        reference_files.append(path)

    u = np.arange(128)

    a = np.repeat(u, 128)
    bidx = np.tile(u, 128)

    ax = a // 2 % 8
    ay = a // 16

    bx = bidx // 2 % 8
    by = bidx // 16

    distance = np.maximum(
        np.abs(ax - bx),
        np.abs(ay - by)
    )

    local = np.flatnonzero(distance <= 1)
    distant = np.flatnonzero(distance > 1)


    def coarse(index):

        x = index // 2 % 8
        y0 = index // 16
        polarity = index % 2

        return (
            ((y0 // 2) * 4 + (x // 2)) * 2
            + polarity
        )


    codes = (
        coarse(a[distant]) * 32
        + coarse(bidx[distant])
    )

    groups, inverse = np.unique(
        codes,
        return_inverse=True
    )

    inverse = inverse.reshape(-1)

    assert len(local) == 1936
    assert len(distant) == 14448
    assert len(groups) == 960

    pair_count = len(local) + len(groups)

    assert pair_count == 2896
    assert 6 * pair_count == 17376

    print("Local pairs:", len(local))
    print("Distant pairs:", len(distant))
    print("Pooled groups:", len(groups))

    pixel = np.arange(128).reshape(8, 8, 2)

    reflection = pixel[:, ::-1, :].reshape(-1)

    np.testing.assert_array_equal(
        reflection[reflection],
        np.arange(128)
    )

    np.testing.assert_array_equal(
        reflection % 2,
        np.arange(128) % 2
    )

    np.testing.assert_array_equal(
        MIRROR[MIRROR],
        np.arange(11)
    )

    print("Spatial reflection: PASS")
    print("Polarity preservation: PASS")
    print("Class mapping: PASS")

    def transform(v):

        v = np.asarray(
            v, dtype=np.float64
        ).reshape(-1)

        assert v.shape == (16384,)
        assert np.isfinite(v).all()

        blocks = []

        for sign in (1.0, -1.0):

            z = np.maximum(sign * v, 0.0)

            pooled = np.sqrt(
                np.bincount(
                    inverse,
                    weights=z[distant] ** 2,
                    minlength=len(groups)
                )
            )

            blocks.append(
                np.concatenate([
                    z[local], pooled
                ])
            )

        features = np.concatenate(blocks)

        norm = np.linalg.norm(features)

        scaled = (
            MAX_COUNT
            * features
            / max(norm, 1e-12)
        )

        return np.rint(
            np.clip(scaled, 0, MAX_COUNT)
        ).astype(np.uint8)

    n = len(y)

    assert n == 1077
    assert pair_count == 2896
    assert PREFIX == 3152

    fine_reflection = (
        reflection[:, None] * 128
        + reflection[None, :]
    ).reshape(-1)

    np.testing.assert_array_equal(
        fine_reflection[fine_reflection],
        np.arange(16384)
    )

    np.testing.assert_array_equal(
        fine_reflection // 128,
        reflection[a]
    )

    np.testing.assert_array_equal(
        fine_reflection % 128,
        reflection[bidx]
    )

    print("All 16384 directed reflections: PASS")


    # ------------------------------------------------------
    # Map each raw pair to its stored feature index.
    # ------------------------------------------------------

    bucket = np.full(
        16384,
        -1,
        dtype=np.int64
    )

    bucket[local] = np.arange(
        len(local),
        dtype=np.int64
    )

    bucket[distant] = (
        len(local) + inverse
    )

    assert bucket.min() == 0
    assert bucket.max() == pair_count - 1

    unique, first = np.unique(
        bucket,
        return_index=True
    )

    np.testing.assert_array_equal(
        unique,
        np.arange(pair_count)
    )

    permutation = bucket[
        fine_reflection[first]
    ]


    # ------------------------------------------------------
    # Verify that reflection commutes with the pooling.
    # Every raw pair must agree with its pooled group.
    # ------------------------------------------------------

    np.testing.assert_array_equal(
        bucket[fine_reflection],
        permutation[bucket]
    )

    np.testing.assert_array_equal(
        np.sort(permutation),
        np.arange(pair_count)
    )

    np.testing.assert_array_equal(
        permutation[permutation],
        np.arange(pair_count)
    )

    assert np.all(
        permutation[:len(local)] < len(local)
    )

    assert np.all(
        permutation[len(local):] >= len(local)
    )

    print("Local-pair reflection: PASS")
    print("Distant-group reflection: PASS")
    print("Pooling compatibility: PASS")
    print("Permutation uniqueness: PASS")
    print("Double reflection identity: PASS")


    # ------------------------------------------------------
    # Independent verification against the frozen slot layout.
    # ------------------------------------------------------

    cells1, channels1, n1 = worker.pair_layout(
        a[local],
        bidx[local],
        8
    )

    cells2, channels2, n2 = worker.pair_layout(
        groups // 32,
        groups % 32,
        4
    )

    cells = np.concatenate([
        cells1,
        cells2
    ])

    channels = np.concatenate([
        channels1,
        n1 + channels2
    ])

    width = n1 + n2

    assert n1 == 144
    assert n2 == 192
    assert width == 336

    original_depth = 352
    depth = int(shape[2])

    assert depth == original_depth + 6 * width

    expected_slots = np.concatenate([
        cells * depth
        + original_depth
        + block * width
        + channels
        for block in range(6)
    ])

    np.testing.assert_array_equal(
        expected_slots,
        slots[PREFIX:]
    )

    print("Frozen temporal channel layout: PASS")
    print("Local channels:", n1)
    print("Distant channels:", n2)
    print("Channels per block:", width)


    # ------------------------------------------------------
    # Apply the exact permutation independently to the
    # positive and negative channels of all three lags.
    # ------------------------------------------------------

    section("MIRRORING ALL ARCHIVED INTEGER INPUTS")

    Q = original.copy()

    Q[:, :PREFIX] = 0

    temporal = Q[:, PREFIX:].reshape(
        n, 6, pair_count
    )

    reflected = np.take(
        temporal,
        permutation,
        axis=2
    )

    QM = np.zeros_like(Q)

    QM[:, PREFIX:] = reflected.reshape(
        n, 6 * pair_count
    )

    assert Q.dtype == np.uint8
    assert QM.dtype == np.uint8

    assert Q.shape == (1077, 20528)
    assert QM.shape == Q.shape

    assert np.all(Q[:, :PREFIX] == 0)
    assert np.all(QM[:, :PREFIX] == 0)

    np.testing.assert_array_equal(
        Q[:, PREFIX:],
        original[:, PREFIX:]
    )

    np.testing.assert_array_equal(
        Q.sum(axis=1),
        QM.sum(axis=1)
    )

    np.testing.assert_array_equal(
        temporal.sum(axis=2),
        reflected.sum(axis=2)
    )

    np.testing.assert_array_equal(
        temporal,
        reflected[:, :, permutation]
    )

    for block in range(6):

        np.testing.assert_array_equal(
            np.sort(temporal[:, block, :], axis=1),
            np.sort(reflected[:, block, :], axis=1)
        )

    print("Original archived counts preserved: PASS")
    print("Per-recording spike counts: PASS")
    print("Per-lag and sign spike counts: PASS")
    print("All channel-count distributions: PASS")
    print("Double reflection of all 1077 inputs: PASS")

    assert int(Q.sum()) == 5966639
    assert int(QM.sum()) == 5966639

    assert int(Q.max()) == 18
    assert int(QM.max()) == 18

    changed = np.any(
        Q != QM,
        axis=1
    )

    print("Recordings:", n)
    print("Original spikes:", int(Q.sum()))
    print("Mirrored spikes:", int(QM.sum()))
    print("Maximum count:", int(QM.max()))
    print("Changed recordings:", int(changed.sum()))

    assert changed.any()

    rng_test = np.random.default_rng(20261226)

    for test_id in range(32):

        matrix = rng_test.normal(
            size=(128, 128)
        )

        mirrored_matrix = matrix[
            np.ix_(reflection, reflection)
        ]

        direct = transform(
            mirrored_matrix
        ).reshape(2, pair_count)

        count_space = transform(
            matrix
        ).reshape(2, pair_count)[:, permutation]

        np.testing.assert_array_equal(
            direct,
            count_space
        )

    print("32 independent direct mirror tests: PASS")

    for i in [
        0,
        1,
        1032,
        1076,
        int(Q.sum(axis=1).argmax())
    ]:

        for label, row in [
            ("Original", Q[i]),
            ("Mirror", QM[i])
        ]:

            end, times = worker.encode(
                row,
                slots,
                size,
                phase
            )

            np.testing.assert_array_equal(
                np.diff(end, prepend=0)[slots],
                row
            )

            assert len(times) == int(row.sum())

            assert times.min() >= 1
            assert times.max() <= 96

        print(
            f"Recording {i}: "
            "Original and mirror encoding PASS"
        )

    destination.mkdir(parents=True, exist_ok=False)
    inputs = destination / "inputs"
    inputs.mkdir()
    for path in reference_files:
        with (inputs / path.name).open("xb") as f:
            f.write(path.read_bytes())
    with (inputs / "mirror_permutation.npy").open("xb") as f:
        np.save(f, permutation, allow_pickle=False)
    with (inputs / "mirror_inputs.npz").open("xb") as f:
        np.savez_compressed(
            f, original=Q, mirrored=QM, y=y, folds=folds, subjects=subjects,
            paths=paths, slots=slots, shape=np.asarray(shape), phase=phase,
            mirror_labels=MIRROR
        )
    print("Verified inputs saved in", inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path, help="temporal_counts.npz from the ordered representation")
    parser.add_argument("references", type=Path, help="Directory with the eight reference_<fold>.npz files")
    parser.add_argument("destination", type=Path, help="New experiment directory")
    args = parser.parse_args()
    prepare(args.counts, args.references, args.destination)
