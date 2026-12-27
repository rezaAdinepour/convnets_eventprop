"""Score fusion for the selected DVS Gesture EventProp ensemble."""

import numpy as np


NUM_CLASSES = 11
SEEDS = (1, 2)
BRANCHES = ("regup", "spatial", "temporal")

GRID2 = {
    (dx, dy): (2 if dx == 0 else 1) * (2 if dy == 0 else 1)
    for dx in (-2, 0, 2)
    for dy in (-2, 0, 2)
}


def scores_array(values):
    """Validate an array of recording-level class scores."""

    values = np.asarray(values, dtype=np.float64)

    if (
        values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] != NUM_CLASSES
    ):
        raise ValueError(f"Invalid score shape {values.shape}")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite class scores")

    return values


def unit(values):
    """Center and L2-normalize each recording over classes."""

    values = scores_array(values)

    centered = values - values.mean(axis=1, keepdims=True)

    norm = np.linalg.norm(centered, axis=1, keepdims=True)

    return centered / np.maximum(norm, 1e-12)


def grid2(views):
    """Combine the nine translated Regup inference views."""

    if set(views) != set(GRID2):
        raise ValueError("Expected exactly nine Grid2 views")

    result = np.zeros_like(scores_array(views[(0, 0)]))

    for offset, weight in GRID2.items():

        values = scores_array(views[offset])

        if values.shape != result.shape:
            raise ValueError(f"Inconsistent view shape at {offset}")

        result += weight * values

    return result / 16.0


def fuse(runs):
    """Fuse two independently trained seeds from each of three branches.

    Each key is (branch, seed).
    Each value is (recording_ids, class_scores).

    Regup scores must already include Grid2 averaging.
    Temporal scores must use the original inference view.
    """

    required = {
        (branch, seed)
        for branch in BRANCHES
        for seed in SEEDS
    }

    if set(runs) != required:
        raise ValueError("Expected all six branch and seed combinations")

    ids = tuple(runs[("regup", 1)][0])

    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Missing or duplicate recording identities")

    means = {}

    for branch in BRANCHES:

        values = []

        for seed in SEEDS:

            recording_ids, logits = runs[(branch, seed)]

            if tuple(recording_ids) != ids:
                raise ValueError(
                    f"Recording order mismatch in {branch} seed {seed}"
                )

            logits = scores_array(logits)

            if logits.shape[0] != len(ids):
                raise ValueError("Incorrect number of score rows")

            values.append(logits)

        means[branch] = unit((values[0] + values[1]) / 2.0)

    spatial = unit(means["regup"] + means["spatial"])

    final = spatial + means["temporal"]

    return {
        "recording_ids": ids,
        "regup": means["regup"],
        "coactivity": means["spatial"],
        "temporal": means["temporal"],
        "spatial_ensemble": spatial,
        "scores": final,
        "prediction": final.argmax(axis=1),
    }
