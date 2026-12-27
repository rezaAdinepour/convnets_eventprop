"""Shared training inputs for the selected EventProp ensemble."""

import hashlib
import json
import sys

from pathlib import Path
from typing import NamedTuple

import numpy as np


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent))

from data import (
    _load_cache,
    BIN_MS,
    BORDER,
    DENOISE_US,
    EVDOWNSAMPLING_PARAMS,
    INPUT_SHAPE,
    SPATIAL_FACTOR,
)


# Historical validation caches. Each contains a disjoint
# subset of the official training split.
FOLDS = (
    ("01-03", 1, 3, 153, 13195816),
    ("04-06", 4, 6, 154, 7096792),
    ("07-09", 7, 9, 143, 9133147),
    ("10-12", 10, 12, 99, 7127206),
    ("13-15", 13, 15, 154, 9162269),
    ("16-18", 16, 18, 143, 9712230),
    ("19-20", 19, 20, 88, 5542001),
    ("21-23", 21, 23, 143, 7596682),
)

CACHE_KEYS = {
    "local": (
        "f8091422cd9a4067",
        "f89627f115e6af23",
        "625096b642ac11cd",
        "6ba9ea922c2c29fa",
        "252fb3fcce18f736",
        "bdc881b3647bfe55",
        "0d7e85b2dcadce80",
        "604df3a3ae1e6e56",
    ),
    "artemis": (
        "897c912a5092cc48",
        "025472204e69bc4d",
        "c6db2f9280d1e8be",
        "a966e6bd0790d72f",
        "ae3f04d67eb2d9a7",
        "5e1705fb3ecfb3fb",
        "6c7ba09c9c629a19",
        "0187d94bd5dc1b3b",
    ),
}

TRAINING_PATHS_SHA256 = (
    "ef4391de9d27f728253d1b509e14b98f"
    "236cf7dff40516144f445f5675690db8"
)


class TrainingFold(NamedTuple):
    name: str
    paths: np.ndarray
    subjects: np.ndarray
    labels: np.ndarray
    lengths: np.ndarray
    spikes: list


def verify_configuration():

    selected = json.loads(
        (HERE / "selection.json").read_text()
    )

    expected = {
        "encoding": "evdownsampling",
        "crop_ms": 4000,
        "evd_parameters": [420.0, 16.0, 1.2],
    }

    if selected["preprocessing"] != expected:
        raise ValueError("Unexpected preprocessing configuration")

    if (
        tuple(EVDOWNSAMPLING_PARAMS) != (420.0, 16.0, 1.2)
        or tuple(INPUT_SHAPE) != (34, 34, 2)
        or BIN_MS != 1
        or BORDER != 1
        or SPATIAL_FACTOR != 4
        or DENOISE_US != 10000
    ):
        raise ValueError("Original encoder settings changed")


def training_index(data_root):

    root = (
        Path(data_root)
        / "DVSGesture"
        / "ibmGestureTrain"
    )

    if not root.is_dir():
        raise FileNotFoundError(root)

    files = sorted(
        p for p in root.glob("user*/*.npy")
        if p.is_file()
    )

    paths = np.array([
        p.relative_to(root).as_posix()
        for p in files
    ])

    if len(paths) != 1077 or len(set(paths)) != 1077:
        raise ValueError("Unexpected training recording count")

    digest = hashlib.sha256(
        ("\n".join(paths) + "\n").encode()
    ).hexdigest()

    if digest != TRAINING_PATHS_SHA256:
        raise ValueError("Training recording identities changed")

    labels = np.array([
        int(p.stem) for p in files
    ], dtype=np.int64)

    subjects = np.array([
        int(p.parent.name.split("_")[0][4:])
        for p in files
    ], dtype=np.int64)

    if set(subjects) != set(range(1, 24)):
        raise ValueError("Unexpected training subjects")

    if set(labels) != set(range(11)):
        raise ValueError("Unexpected gesture classes")

    return paths, subjects, labels


def training_folds(data_root, cache_root, location):

    verify_configuration()

    paths, subjects, labels = training_index(data_root)

    keys = CACHE_KEYS[location]

    seen = set()

    for specification, key in zip(
        FOLDS, keys, strict=True
    ):

        name, low, high, count, expected_spikes = specification

        index = np.flatnonzero(
            (subjects >= low) & (subjects <= high)
        )

        if len(index) != count:
            raise ValueError(f"{name}: recording count mismatch")

        ids = paths[index]

        if seen.intersection(ids):
            raise ValueError(f"{name}: overlapping recordings")

        seen.update(ids)

        cache = (
            Path(cache_root)
            / f"evdownsampling_crop4000_{key}.npz"
        )

        if not cache.is_file():
            raise FileNotFoundError(cache)

        spikes, y, lengths = _load_cache(cache)

        np.testing.assert_array_equal(y, labels[index])

        if len(spikes) != count or lengths.shape != (count,):
            raise ValueError(f"{name}: invalid cache shape")

        if lengths.min() <= 0 or lengths.max() > 4000:
            raise ValueError(f"{name}: invalid duration")

        total = 0

        for path, spike, length in zip(
            ids, spikes, lengths, strict=True
        ):

            end = spike.end_spikes
            times = spike.spike_times

            if (
                end.shape != (34 * 34 * 2,)
                or end[0] < 0
                or np.any(end[1:] < end[:-1])
                or end[-1] != len(times)
                or times.ndim != 1
                or len(times) == 0
            ):
                raise ValueError(f"Invalid spike layout: {path}")

            if (
                not np.isfinite(times).all()
                or times.min() < 0
                or times.max() >= length
                or np.any(times != np.floor(times))
            ):
                raise ValueError(f"Invalid spike times: {path}")

            total += len(times)

        if total != expected_spikes:
            raise ValueError(
                f"{name}: expected {expected_spikes} spikes, "
                f"received {total}"
            )

        yield TrainingFold(
            name,
            ids,
            subjects[index],
            y,
            lengths,
            spikes,
        )

    if len(seen) != 1077:
        raise ValueError("Incomplete training coverage")
