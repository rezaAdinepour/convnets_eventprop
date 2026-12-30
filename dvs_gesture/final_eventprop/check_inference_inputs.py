"""Verify inference inputs using official training recordings only."""

import argparse
import hashlib
import sys

from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import networks as net

from final_models import check_environment

from inference_inputs import (
    prepare_inputs,
    inference_views,
    inference_buffer,
    shift_regup,
)

from preprocessing import training_folds

from features import input_layout

from fusion import GRID2, grid2

from train_final import check_hash

from ml_genn.utils.data import batch_spikes


def check_grid_weights():

    offsets = list(
        product((-2, 0, 2), repeat=2)
    )

    assert set(offsets) == set(GRID2)

    assert len(GRID2) == 9
    assert sum(GRID2.values()) == 16

    expected = np.array(
        [[1, 2, 1, 2, 4, 2, 1, 2, 1, 0, 0]],
        dtype=np.float64,
    ) / 16.0

    test_scores = {
        offset: np.eye(11, dtype=np.float64)[[i]]
        for i, offset in enumerate(offsets)
    }

    np.testing.assert_array_equal(
        grid2(test_scores),
        expected,
    )

    try:
        shift_regup([], 1, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid offset accepted")

    print("Grid2 offsets PASS")
    print("Grid2 weighting PASS")
    print("Invalid offset rejection PASS")


def check_translation(original, moved, dx, dy):

    counts = np.diff(
        np.asarray(original.end_spikes, dtype=np.int64),
        prepend=0,
    )

    neuron = np.arange(34 * 34 * 2)

    x = (neuron // 2) % 34
    y = neuron // 68

    nx = x + dx
    ny = y + dy

    keep = (
        (nx >= 1)
        & (nx <= 32)
        & (ny >= 1)
        & (ny <= 32)
    )

    destination = (
        (ny[keep] * 34 + nx[keep]) * 2
        + neuron[keep] % 2
    )

    expected = np.zeros_like(counts)

    expected[destination] = counts[keep]

    np.testing.assert_array_equal(
        moved.end_spikes,
        np.cumsum(expected),
    )

    mask = np.repeat(keep, counts)

    np.testing.assert_array_equal(
        moved.spike_times,
        original.spike_times[mask],
    )

    assert len(moved.spike_times) <= len(
        original.spike_times
    )


def check_feature_inputs(branch, samples, digest):

    slots, shape, phase = input_layout(branch)

    size = int(np.prod(shape))

    total = 0

    for sample in samples:

        end = np.asarray(
            sample.end_spikes, dtype=np.int64
        )

        times = sample.spike_times

        assert end.shape == (size,)

        counts = np.diff(end, prepend=0)

        assert counts.min() >= 0
        assert counts.max() <= 63

        assert int(end[-1]) == len(times)

        assert np.isfinite(times).all()
        assert times.min() >= 1
        assert times.max() <= 96

        recovered = counts[slots]

        assert int(recovered.sum()) == len(times)

        digest.update(
            recovered.astype(np.uint8).tobytes()
        )

        neuron = np.repeat(
            np.arange(size),
            counts,
        )

        starts = end - counts

        ordinal = (
            np.arange(len(times))
            - starts[neuron]
        )

        expected_times = 1 + np.floor(
            96 * (ordinal + phase[neuron])
            / counts[neuron]
        )

        np.testing.assert_array_equal(
            times,
            expected_times,
        )

        total += len(times)

    return total


def check_batch_padding(branch, samples):

    size = net.model.INFERENCE_BATCH_SIZE

    capacity = inference_buffer(branch, samples)

    for start in range(0, len(samples), size):

        part = samples[start:start + size]

        result = batch_spikes(part, size)

        expected_spikes = sum(
            len(x.spike_times) for x in part
        )

        assert len(result.spike_times) == expected_spikes

        assert len(result.spike_times) <= capacity

        assert result.end_spikes.shape == (
            size,
            int(np.prod(net.SHAPES[branch])),
        )

        if len(part) < size:

            assert np.all(
                result.end_spikes[len(part):]
                == expected_spikes
            )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("training", type=Path)

    args = parser.parse_args()

    print("=" * 76)
    print("FINAL EVENTPROP INFERENCE INPUT VERIFICATION")
    print("=" * 76)

    print("Environment:", check_environment())

    check_grid_weights()

    with np.load(
        args.training
        / "regup_seed1"
        / "training_manifest.npz",
        allow_pickle=False,
    ) as z:

        training_paths = z["original_paths"].copy()
        probe_indices = z["probe_indices"].copy()

    assert len(training_paths) == 1077
    assert len(probe_indices) == 32

    with np.load(
        args.training
        / "regup_seed1"
        / "reload.npz",
        allow_pickle=False,
    ) as z:

        np.testing.assert_array_equal(
            training_paths[probe_indices],
            z["paths"],
        )

    print("Training manifest PASS")
    print("All 32 probe identities PASS")

    totals = {
        branch: 0
        for branch in net.BRANCHES
    }

    hashes = {
        name: hashlib.sha256()
        for name in ("raw", "spatial", "temporal")
    }

    all_ids = []

    grid_recordings = 0
    fold_count = 0

    for batch in training_folds(
        args.data,
        args.cache,
        "local",
    ):

        print()
        print(
            f"Fold {batch.name} "
            f"N={len(batch.paths)}",
            flush=True,
        )

        ids, prepared = prepare_inputs(
            batch.paths,
            batch.spikes,
            batch.lengths,
        )

        np.testing.assert_array_equal(
            np.asarray(ids),
            batch.paths,
        )

        all_ids.extend(ids)

        assert set(prepared) == set(net.BRANCHES)

        for name, sample, length in zip(
            ids,
            prepared["regup"],
            batch.lengths,
            strict=True,
        ):

            raw = hashes["raw"]

            raw.update(
                name.encode() + b"\0"
            )

            raw.update(
                np.asarray(
                    [length], dtype="<i8"
                ).tobytes()
            )

            raw.update(
                np.asarray(
                    sample.end_spikes,
                    dtype="<i8",
                ).tobytes()
            )

            raw.update(
                np.asarray(
                    sample.spike_times,
                    dtype="<f8",
                ).tobytes()
            )

            totals["regup"] += len(
                sample.spike_times
            )

        for branch in ("spatial", "temporal"):

            totals[branch] += check_feature_inputs(
                branch,
                prepared[branch],
                hashes[branch],
            )

            views = list(
                inference_views(
                    branch,
                    prepared[branch]
                )
            )

            assert len(views) == 1
            assert views[0][0] == (0, 0)
            assert views[0][1] is prepared[branch]

        print("Spatial feature encoding PASS")
        print("Temporal feature encoding PASS")
        print("Original-view-only inference PASS")

        observed = set()

        for offset, shifted in inference_views(
            "regup",
            prepared["regup"],
        ):

            assert offset not in observed

            observed.add(offset)

            dx, dy = offset

            assert len(shifted) == len(ids)

            for original, moved in zip(
                prepared["regup"],
                shifted,
                strict=True,
            ):

                check_translation(
                    original,
                    moved,
                    dx,
                    dy,
                )

            grid_recordings += len(shifted)

            del shifted

        assert observed == set(GRID2)

        print("All nine Grid2 translations PASS")
        print("Spike timing preservation PASS")
        print("Polarity preservation PASS")
        print("Spatial boundary cropping PASS")

        for branch in net.BRANCHES:

            check_batch_padding(
                branch,
                prepared[branch],
            )

        print("GPU input buffer capacity PASS")
        print("Incomplete-batch padding PASS")

        fold_count += 1

        del prepared

    np.testing.assert_array_equal(
        np.asarray(all_ids),
        training_paths,
    )

    assert fold_count == 8

    assert len(all_ids) == 1077

    assert len(set(all_ids)) == 1077

    assert grid_recordings == 9693

    print()
    print("=" * 76)
    print("FINAL INPUT REPRODUCIBILITY")
    print("=" * 76)

    for key in ("raw", "spatial", "temporal"):

        print(
            key,
            "SHA256:",
            hashes[key].hexdigest(),
        )

        check_hash(key, hashes[key])

    assert totals["regup"] == 68566143
    assert totals["spatial"] == 2598714
    assert totals["temporal"] == 7576909

    print()
    print("Training recordings:", len(all_ids))
    print("Training folds:", fold_count)
    print("Grid2 recording views:", grid_recordings)

    print("Regup original spikes:", totals["regup"])
    print("Spatial spikes:", totals["spatial"])
    print("Temporal spikes:", totals["temporal"])

    print("Recording identity alignment PASS")
    print("All inference representations PASS")
    print("All Grid2 input checks PASS")

    print("Archived feature replacement: NO")
    print("GPU compilation: NO")
    print("New training: NO")
    print("Official test accessed: NO")

    print("STAGE 4.1.2 INPUT VERIFICATION PASS")


if __name__ == "__main__":
    main()
