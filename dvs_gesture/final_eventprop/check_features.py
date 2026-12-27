"""Verify extracted features against the frozen validation experiment."""

import argparse
import hashlib
import json
import sys

from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from preprocessing import training_folds

from features import (
    DT,
    LAGS,
    PREFIX,
    PERMUTATION,
    MIRROR_LABELS,
    extract_features,
    mirror_temporal,
    input_layout,
    encode,
    make_layout,
)

from motion_grid import check_geometry


def compare(name, actual, reference, paths):

    assert actual.shape == reference.shape
    assert actual.dtype == reference.dtype

    delta = np.abs(
        actual.astype(np.int16)
        - reference.astype(np.int16)
    )

    rows = np.flatnonzero(
        np.any(delta != 0, axis=1)
    )

    changed = int(np.count_nonzero(delta))

    print(
        f"  {name:20s} "
        f"ChangedRows={len(rows):4d} "
        f"ChangedValues={changed:6d} "
        f"MaxDelta={delta.max()} "
        f"Spikes={int(actual.sum())}"
    )

    for i in rows[:5]:

        columns = np.flatnonzero(delta[i])

        for j in columns[:3]:

            print(
                f"    {paths[i]} "
                f"Channel={j} "
                f"Reference={reference[i, j]} "
                f"New={actual[i, j]}"
            )

    return changed


def check_encoding(branch, counts):

    slots, shape, phase = input_layout(branch)
    size = int(np.prod(shape))

    examples = np.unique([
        0,
        len(counts) - 1,
        int(counts.sum(axis=1).argmax()),
        int(counts.sum(axis=1).argmin()),
    ])

    for i in examples:

        end, times = encode(
            counts[i], slots, size, phase
        )

        assert len(end) == size
        assert len(times) == int(counts[i].sum())

        np.testing.assert_array_equal(
            np.diff(end, prepend=0)[slots],
            counts[i]
        )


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

    selected = json.loads(
        (HERE / "selection.json").read_text()
    )

    print("=" * 76)
    print("EVENTPROP FEATURE VERIFICATION")
    print("=" * 76)

    print("NumPy:", np.__version__)
    print("Location:", args.location)

    check_geometry()

    assert DT == 20
    assert tuple(LAGS) == (1, 4, 8)

    assert selected["method"] == "B_center_scale"

    assert selected["branches"]["temporal"]["mirror_training"]
    assert not selected["branches"]["temporal"]["mirror_inference"]

    print("Synthetic geometry verification PASS")

    spatial_path = (
        args.experiments
        / "dvs_countcv.L6CsR1p7"
        / "inputs"
        / "multiscale_counts.npz"
    )

    temporal_dir = (
        args.experiments
        / "dvs_geometry8.12653065"
        / "center_scale"
        / "source"
        / "inputs"
    )

    with np.load(
        spatial_path, allow_pickle=False
    ) as z:

        spatial_ref = z["full"]
        y = z["y"]
        paths = z["paths"]
        subjects = z["subjects"]
        folds = z["fold"]

        geometry = {
            key: z[key]
            for key in (
                "local_pair_i",
                "local_pair_j",
                "distant_pair_i",
                "distant_pair_j",
                "group_codes",
            )
        }

        archived_slots, archived_shape = make_layout(
            "full", geometry
        )

    with np.load(
        temporal_dir / "mirror_inputs.npz",
        allow_pickle=False
    ) as z:

        temporal_ref = z["original"]
        mirrored_ref = z["mirrored"]

        np.testing.assert_array_equal(paths, z["paths"])
        np.testing.assert_array_equal(y, z["y"])
        np.testing.assert_array_equal(subjects, z["subjects"])
        np.testing.assert_array_equal(folds, z["folds"])

        np.testing.assert_array_equal(
            MIRROR_LABELS, z["mirror_labels"]
        )

        slots, shape, phase = input_layout("temporal")

        np.testing.assert_array_equal(slots, z["slots"])
        np.testing.assert_array_equal(shape, z["shape"])
        np.testing.assert_array_equal(phase, z["phase"])

    slots, shape, phase = input_layout("spatial")

    np.testing.assert_array_equal(
        slots, archived_slots
    )

    assert tuple(shape) == tuple(archived_shape)

    np.testing.assert_array_equal(
        phase,
        np.random.default_rng(1).random(
            int(np.prod(shape))
        )
    )

    previous_permutation = np.load(
        temporal_dir / "mirror_permutation.npy",
        allow_pickle=False
    )

    np.testing.assert_array_equal(
        previous_permutation, PERMUTATION
    )

    np.testing.assert_array_equal(
        MIRROR_LABELS[MIRROR_LABELS],
        np.arange(11)
    )

    assert spatial_ref.shape == (1077, 16640)
    assert temporal_ref.shape == (1077, 20528)
    assert mirrored_ref.shape == temporal_ref.shape

    print("Spatial feature layout PASS")
    print("Temporal feature layout PASS")
    print("Mirror permutation PASS")
    print("Fixed encoding phase PASS")
    print("All recording identities PASS")

    names = ["Spatial", "Center Scale", "Mirrored"]

    differences = np.zeros(3, dtype=np.int64)
    totals = np.zeros(3, dtype=np.int64)

    hashes = [
        hashlib.sha256() for _ in names
    ]

    seen = np.zeros(1077, dtype=bool)

    batches = training_folds(
        args.data,
        args.cache,
        args.location
    )

    for f, batch in enumerate(batches):

        idx = np.flatnonzero(folds == f)

        assert not seen[idx].any()

        np.testing.assert_array_equal(
            batch.paths, paths[idx]
        )

        np.testing.assert_array_equal(
            batch.labels, y[idx]
        )

        np.testing.assert_array_equal(
            batch.subjects, subjects[idx]
        )

        print(
            f"\nFold {batch.name} N={len(idx)}",
            flush=True
        )

        spatial, temporal = extract_features(
            batch.spikes,
            batch.lengths
        )

        mirrored = mirror_temporal(temporal)

        np.testing.assert_array_equal(
            mirror_temporal(mirrored),
            temporal
        )

        assert not temporal[:, :PREFIX].any()

        outputs = (spatial, temporal, mirrored)

        references = (
            spatial_ref[idx],
            temporal_ref[idx],
            mirrored_ref[idx],
        )

        for j, (actual, reference) in enumerate(
            zip(outputs, references, strict=True)
        ):

            differences[j] += compare(
                names[j],
                actual,
                reference,
                batch.paths
            )

            totals[j] += int(actual.sum())

            hashes[j].update(
                actual.tobytes(order="C")
            )

        check_encoding("spatial", spatial)
        check_encoding("temporal", temporal)
        check_encoding("temporal", mirrored)

        # Check that extracting a recording in isolation
        # gives the same result as extracting the entire fold.
        single_s, single_t = extract_features(
            batch.spikes[:1],
            batch.lengths[:1]
        )

        np.testing.assert_array_equal(
            single_s[0], spatial[0]
        )

        np.testing.assert_array_equal(
            single_t[0], temporal[0]
        )

        print("  Spike encoding PASS")
        print("  Single recording consistency PASS")

        seen[idx] = True

    assert seen.all()

    print()
    print("=" * 76)
    print("FINAL FEATURE VERIFICATION")
    print("=" * 76)

    print("Recordings:", int(seen.sum()))
    print("Subjects:", len(np.unique(subjects)))
    print("Folds:", len(np.unique(folds)))

    for j, name in enumerate(names):

        print()
        print(name)
        print("  Total spikes:", totals[j])
        print("  Changed values:", differences[j])
        print("  SHA256:", hashes[j].hexdigest())

    total_values = (
        spatial_ref.size
        + temporal_ref.size
        + mirrored_ref.size
    )

    print()
    print("Feature values compared:", total_values)
    print("Total changed values:", int(differences.sum()))

    print("New training: NO")
    print("New GPU inference: NO")
    print("Official test data accessed: NO")

    if differences.any():
        raise RuntimeError(
            "Extracted features differ from frozen counts. "
            "Inspect mismatch diagnostics before continuing."
        )

    assert totals[1] == 7576909
    assert totals[2] == 7576909

    print("Full spatial features PASS")
    print("Center Scale temporal features PASS")
    print("Mirrored temporal features PASS")
    print("STAGE 2.3 FEATURE EXTRACTION PASS")


if __name__ == "__main__":
    main()
