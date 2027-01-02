"""Single ConvSNN inputs for fixed subject-separated development."""

import hashlib
import io
import sys

from pathlib import Path

import numpy as np


DVS = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(DVS / "final_eventprop"))

import features as ft


TEMPORAL_FILE = (
    "dvs_geometry8.12653065/center_scale/"
    "source/inputs/mirror_inputs.npz"
)

SPATIAL_FILE = (
    "dvs_countcv.L6CsR1p7/inputs/"
    "multiscale_counts.npz"
)

TEMPORAL_HASH = (
    "47a462252731956937dc1e10b9ed147d"
    "c160350688d57f47d556b5b926e8271c"
)

SPATIAL_HASH = (
    "d4caef1619c5ec3d155ee35e12acc181"
    "de00f6ab4c0a97ec626cb73e4f1899e6"
)

PREFIX = 3152
DEPTH = 2368
SPATIAL_DEPTH = 352
BATCH = 32
SEED = 1


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72, flush=True)


def verified(path, expected):

    content = path.read_bytes()

    actual = hashlib.sha256(content).hexdigest()

    if actual != expected:
        raise ValueError(f"Checksum mismatch: {path}")

    print("Verified:", path.name)

    return np.load(
        io.BytesIO(content),
        allow_pickle=False,
    )


def reflection(side):

    return np.arange(
        side * side * 2,
        dtype=np.int64
    ).reshape(
        side, side, 2
    )[:, ::-1, :].reshape(-1)


def pair_reflection(a, b, flip):

    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)

    size = len(flip)

    keys = a * size + b

    assert np.all(a <= b)
    assert np.all(np.diff(keys) > 0)

    left = flip[a]
    right = flip[b]

    reflected = (
        np.minimum(left, right) * size
        + np.maximum(left, right)
    )

    permutation = np.searchsorted(
        keys, reflected
    )

    assert np.all(permutation < len(keys))

    np.testing.assert_array_equal(
        keys[permutation], reflected
    )

    np.testing.assert_array_equal(
        permutation[permutation],
        np.arange(len(keys))
    )

    return permutation


def spatial_permutation(geometry):

    fine = reflection(8)
    coarse = reflection(4)

    local = pair_reflection(
        geometry["local_pair_i"],
        geometry["local_pair_j"],
        fine,
    )

    codes = geometry["group_codes"]

    distant = pair_reflection(
        codes // 32,
        codes % 32,
        coarse,
    )

    assert len(local) == 1032
    assert len(distant) == 480

    pairs = np.concatenate([
        local,
        len(local) + distant,
    ])

    assert len(pairs) == 1512

    permutation = np.concatenate([
        fine,
        128 + pairs,
        128 + len(pairs) + pairs,
    ])

    assert len(permutation) == PREFIX

    np.testing.assert_array_equal(
        np.sort(permutation),
        np.arange(PREFIX)
    )

    np.testing.assert_array_equal(
        permutation[permutation],
        np.arange(PREFIX)
    )

    np.testing.assert_array_equal(
        fine % 2,
        np.arange(128) % 2
    )

    np.testing.assert_array_equal(
        coarse % 2,
        np.arange(32) % 2
    )

    return permutation


def load_data(root):

    if not __debug__:
        raise RuntimeError("Assertions must be enabled")

    root = Path(root)

    section("SOURCE AND RECORDING VERIFICATION")

    with verified(
        root / TEMPORAL_FILE,
        TEMPORAL_HASH
    ) as z:

        temporal = z["original"]
        reflected = z["mirrored"]

        y = z["y"].astype(np.int64)
        paths = z["paths"].astype(str)
        subjects = z["subjects"].astype(np.int64)

        slots = z["slots"].astype(np.int64)
        shape = tuple(map(int, z["shape"]))
        phase = z["phase"]

        np.testing.assert_array_equal(
            z["mirror_labels"],
            ft.MIRROR_LABELS
        )

    with verified(
        root / SPATIAL_FILE,
        SPATIAL_HASH
    ) as z:

        spatial = z["compact"]

        np.testing.assert_array_equal(
            paths, z["paths"].astype(str)
        )

        np.testing.assert_array_equal(y, z["y"])

        np.testing.assert_array_equal(
            subjects, z["subjects"]
        )

        geometry = {
            key: z[key].astype(np.int64)
            for key in (
                "local_pair_i",
                "local_pair_j",
                "distant_pair_i",
                "distant_pair_j",
                "group_codes",
            )
        }

    assert temporal.shape == (1077, 20528)
    assert spatial.shape == (1077, 3152)

    assert temporal.dtype == np.uint8
    assert spatial.dtype == np.uint8

    assert shape == (4, 4, 2368)

    assert len(np.unique(paths)) == 1077
    assert set(subjects) == set(range(1, 24))
    assert set(y) == set(range(11))

    assert not temporal[:, :PREFIX].any()

    expected_slots, expected_shape, expected_phase = (
        ft.input_layout("temporal")
    )

    np.testing.assert_array_equal(
        slots, expected_slots
    )

    np.testing.assert_array_equal(
        phase, expected_phase
    )

    assert shape == expected_shape

    compact_slots, compact_shape = ft.make_layout(
        "compact", geometry
    )

    assert compact_shape == (4, 4, 352)

    mapped = (
        compact_slots // SPATIAL_DEPTH * DEPTH
        + compact_slots % SPATIAL_DEPTH
    )

    np.testing.assert_array_equal(
        slots[:PREFIX], mapped
    )

    assert np.all(
        slots[PREFIX:] % DEPTH >= SPATIAL_DEPTH
    )

    print("All 1077 recording identities PASS")
    print("Spatial slot alignment PASS")
    print("Temporal slot alignment PASS")
    print("Fixed encoding phase PASS")

    section("FIXED SUBJECT SPLIT")

    train = np.flatnonzero(subjects <= 20)
    valid = np.flatnonzero(subjects >= 21)

    assert len(train) == 934
    assert len(valid) == 143

    assert set(subjects[train]) == set(range(1, 21))

    assert set(subjects[valid]) == {21, 22, 23}

    assert set(paths[train]).isdisjoint(
        set(paths[valid])
    )

    np.testing.assert_array_equal(
        np.bincount(y[valid], minlength=11),
        np.full(11, 13)
    )

    print("Original training recordings:", len(train))
    print("Validation recordings:", len(valid))
    print("Subject separation PASS")
    print("Recording separation PASS")

    section("HORIZONTAL REFLECTION VERIFICATION")

    permutation = spatial_permutation(geometry)

    spatial_mirror = spatial[train][:, permutation]

    np.testing.assert_array_equal(
        spatial_mirror[:, permutation],
        spatial[train]
    )

    np.testing.assert_array_equal(
        spatial_mirror.sum(axis=1),
        spatial[train].sum(axis=1)
    )

    temporal_mirror = ft.mirror_temporal(
        temporal[train]
    )

    np.testing.assert_array_equal(
        temporal_mirror,
        reflected[train]
    )

    np.testing.assert_array_equal(
        ft.MIRROR_LABELS[ft.MIRROR_LABELS],
        np.arange(11)
    )

    print("Spatial mean reflection PASS")
    print("Local pair reflection PASS")
    print("Distant pair reflection PASS")
    print("Temporal archive reflection PASS")
    print("Polarity preservation PASS")
    print("Label reflection PASS")

    section("BUILDING SINGLE NETWORK INPUTS")

    control = np.concatenate([
        temporal,
        temporal_mirror,
    ])

    combined = control.copy()

    combined[:1077, :PREFIX] = spatial
    combined[1077:, :PREFIX] = spatial_mirror

    labels = np.concatenate([
        y,
        ft.MIRROR_LABELS[y[train]],
    ])

    users = np.concatenate([
        subjects,
        subjects[train],
    ])

    names = np.concatenate([
        paths,
        paths[train],
    ])

    tr = np.flatnonzero(users <= 20)
    va = np.flatnonzero(users >= 21)

    assert len(tr) == 1868
    assert len(va) == 143

    assert combined.shape == (2011, 20528)

    np.testing.assert_array_equal(
        va, valid
    )

    np.testing.assert_array_equal(
        combined[:, PREFIX:],
        control[:, PREFIX:]
    )

    np.testing.assert_array_equal(
        combined[1077:].sum(axis=1),
        combined[train].sum(axis=1)
    )

    assert set(names[tr]).isdisjoint(
        set(names[va])
    )

    assert combined.max() <= 63

    print("Training samples:", len(tr))
    print("Validation samples:", len(va))
    print("Training-only augmentation PASS")
    print("Temporal feature preservation PASS")

    return {
        "temporal": control,
        "combined": combined,
        "labels": labels,
        "subjects": users,
        "paths": names,
        "train": tr,
        "validation": va,
        "slots": slots,
        "shape": shape,
        "phase": phase,
    }


def check(data):

    section("COMPLETE SPIKE ENCODING VERIFICATION")

    slots = data["slots"]
    shape = data["shape"]
    phase = data["phase"]

    control = data["temporal"]
    combined = data["combined"]

    size = int(np.prod(shape))

    temporal_neurons = (
        np.arange(size) % DEPTH >= SPATIAL_DEPTH
    )

    for i in range(len(combined)):

        end0, time0 = ft.encode(
            control[i], slots, size, phase
        )

        end1, time1 = ft.encode(
            combined[i], slots, size, phase
        )

        counts0 = np.diff(end0, prepend=0)
        counts1 = np.diff(end1, prepend=0)

        np.testing.assert_array_equal(
            counts0[temporal_neurons],
            counts1[temporal_neurons]
        )

        mask = np.repeat(
            temporal_neurons, counts1
        )

        np.testing.assert_array_equal(
            time0,
            time1[mask]
        )

        assert len(time1) == int(combined[i].sum())

        if (i + 1) % 500 == 0:
            print("Checked:", i + 1, flush=True)

    print("Encoding checks:", len(combined))
    print("Temporal spike timing preservation PASS")
    print("Per-neuron spike conservation PASS")

    section("EVENTPROP INPUT CAPACITY")

    for key in ("temporal", "combined"):

        counts = data[key]

        maximum = int(counts.sum(axis=1).max())
        buffer = maximum * BATCH

        print("\nRepresentation:", key)
        print("Maximum recording spikes:", maximum)
        print("Maximum neuron spikes:", int(counts.max()))
        print("Batch input capacity:", buffer)
        print(
            "Input SHA256:",
            hashlib.sha256(
                counts.tobytes(order="C")
            ).hexdigest()
        )

        expected = {
            "temporal": 293344,
            "combined": 377568,
        }

        assert buffer == expected[key]

    section("SINGLE CONVSNN INPUT PREFLIGHT PASS")

    print("Architectures: 1")
    print("Trainable weights: 343808")
    print("Fixed validation split: YES")
    print("Cross-validation: NO")
    print("Ensemble: NO")
    print("TTA: NO")
    print("Official test accessed: NO")
    print("GPU compilation: NO")
    print("Training performed: NO")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: inputs.py EXPERIMENT_ARCHIVE_ROOT"
        )

    print("NumPy:", np.__version__)

    data = load_data(Path(sys.argv[1]))

    check(data)
