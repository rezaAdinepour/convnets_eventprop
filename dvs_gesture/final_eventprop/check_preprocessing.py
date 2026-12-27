"""Verify shared training inputs against frozen EventProp features."""

import argparse
import hashlib
import sys

from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "mirror_tta"))

from preprocessing import (
    training_folds,
    verify_configuration,
)

from data import crop_events
from motion_grid import frames_from_cache, motion_views


def verify_crop():

    events = np.array(
        [(8000,), (4007999,), (4008000,), (4008001,)],
        dtype=[("t", np.int64)],
    )

    cropped = crop_events(events, 4000)

    np.testing.assert_array_equal(
        cropped["t"],
        [8000, 4007999]
    )


def activity_mean(spikes, length):

    frames = frames_from_cache(
        spikes.end_spikes,
        spikes.spike_times,
        length
    )

    if int(frames.sum()) != len(spikes.spike_times):
        raise ValueError("Spike conservation failure")

    hard = next(motion_views(frames))

    values = np.ascontiguousarray(
        hard, dtype=np.float32
    )

    return np.sqrt(values).mean(axis=0)


def main():

    if not __debug__:
        raise RuntimeError("Assertions must be enabled")

    parser = argparse.ArgumentParser()

    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("experiments", type=Path)

    parser.add_argument(
        "--location",
        choices=("local", "artemis"),
        required=True
    )

    args = parser.parse_args()

    print("=" * 70)
    print("EVENTPROP PREPROCESSING VERIFICATION")
    print("=" * 70)

    print("NumPy:", np.__version__)
    print("Location:", args.location)

    verify_configuration()
    verify_crop()

    print("Frozen encoder settings PASS")
    print("Four-second crop boundary PASS")

    spatial_file = (
        args.experiments
        / "dvs_countcv.L6CsR1p7"
        / "inputs"
        / "multiscale_counts.npz"
    )

    temporal_file = (
        args.experiments
        / "dvs_geometry8.12653065"
        / "center_scale"
        / "reference.npz"
    )

    with np.load(
        spatial_file, allow_pickle=False
    ) as z:

        paths = z["paths"]
        y = z["y"]
        subjects = z["subjects"]
        folds = z["fold"]
        reference = z["full"][:, :128].copy()

        assert int(z["max_count"]) == 63

    with np.load(
        temporal_file, allow_pickle=False
    ) as z:

        np.testing.assert_array_equal(paths, z["paths"])
        np.testing.assert_array_equal(y, z["y"])
        np.testing.assert_array_equal(subjects, z["subjects"])
        np.testing.assert_array_equal(folds, z["folds"])

    assert len(paths) == 1077
    assert reference.shape == (1077, 128)

    print("Spatial and temporal identity alignment PASS")

    total_spikes = 0
    total_recordings = 0
    max_length = 0

    means = np.empty((1077, 128), dtype=np.float32)
    filled = np.zeros(1077, dtype=bool)

    digest = hashlib.sha256()

    print()
    print("Checking all eight training folds")

    batches = training_folds(
        args.data,
        args.cache,
        args.location
    )

    for f, batch in enumerate(batches):

        idx = np.flatnonzero(folds == f)

        assert not filled[idx].any()

        np.testing.assert_array_equal(batch.paths, paths[idx])
        np.testing.assert_array_equal(batch.labels, y[idx])

        np.testing.assert_array_equal(
            batch.subjects,
            subjects[idx]
        )

        count = 0

        for row, name, spike, length in zip(
            idx,
            batch.paths,
            batch.spikes,
            batch.lengths,
            strict=True,
        ):

            means[row] = activity_mean(spike, length)

            digest.update(str(name).encode() + b"\0")

            digest.update(
                np.asarray([length], dtype="<i8").tobytes()
            )

            digest.update(
                np.asarray(
                    spike.end_spikes, dtype="<i8"
                ).tobytes()
            )

            digest.update(
                np.asarray(
                    spike.spike_times, dtype="<f8"
                ).tobytes()
            )

            count += len(spike.spike_times)

        filled[idx] = True

        total_spikes += count
        total_recordings += len(idx)
        max_length = max(max_length, int(batch.lengths.max()))

        print(
            f"Fold {batch.name} "
            f"N={len(idx):3d} "
            f"Spikes={count:9d} "
            f"MaxDuration={batch.lengths.max()} "
            f"PASS",
            flush=True
        )

    assert filled.all()
    assert total_recordings == 1077
    assert total_spikes == 68566143

    normalized = means / np.maximum(
        np.linalg.norm(means, axis=1, keepdims=True),
        1e-12
    )

    reconstructed = np.rint(
        63 * normalized
    ).astype(np.uint8)

    difference = (
        reconstructed.astype(np.int16)
        - reference.astype(np.int16)
    )

    changed = np.flatnonzero(
        np.any(difference != 0, axis=1)
    )

    print()
    print("=" * 70)
    print("PREPROCESSING RESULTS")
    print("=" * 70)

    print("Recordings:", total_recordings)
    print("Subjects:", len(np.unique(subjects)))
    print("Spikes:", total_spikes)
    print("Maximum recording duration:", max_length)
    print("Activity values verified:", reference.size)
    print("Changed recordings:", len(changed))
    print("Changed activity values:", np.count_nonzero(difference))
    print("Maximum count difference:", np.abs(difference).max())
    print("Canonical spike SHA256:", digest.hexdigest())

    if len(changed):

        for i in changed[:20]:

            print(
                f"Mismatch: {paths[i]} "
                f"Channels={np.count_nonzero(difference[i])} "
                f"MaxDelta={np.abs(difference[i]).max()}"
            )

        raise RuntimeError(
            "Activity counts differ from the archived reference"
        )

    print("All training recording identities PASS")
    print("All eight subject splits PASS")
    print("Spike conservation PASS")
    print("Archived spatial activity counts PASS")
    print("Official test data accessed: NO")
    print("New GPU inference: NO")
    print("New training: NO")
    print("STAGE 2.2 PREPROCESSING PASS")


if __name__ == "__main__":
    main()
