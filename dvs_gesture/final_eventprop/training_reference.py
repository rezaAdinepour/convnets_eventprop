"""Verified integer temporal inputs for training reproducibility."""

import hashlib
import io

from pathlib import Path

import numpy as np

import features as ft


ARCHIVE_SHA256 = (
    "47a462252731956937dc1e10b9ed147d"
    "c160350688d57f47d556b5b926e8271c"
)

MAX_CHANGED_VALUES = 1
BOUNDARY_TOLERANCE = 1e-7


def verify_rounding(raw, calculated, frozen):

    raw = float(raw)
    calculated = int(calculated)
    frozen = int(frozen)

    if not np.isfinite(raw):
        raise FloatingPointError("Non-finite feature")

    if abs(calculated - frozen) != 1:
        raise ValueError("Difference exceeds one spike")

    if int(np.rint(raw)) != calculated:
        raise ValueError("Inconsistent recomputed feature")

    boundary = (calculated + frozen) / 2.0

    distance = abs(raw - boundary)

    if distance > BOUNDARY_TOLERANCE:
        raise ValueError(
            f"Difference away from rounding boundary: {distance}"
        )

    return distance


class TemporalReference:

    def __init__(self, path):

        path = Path(path)

        content = path.read_bytes()

        actual = hashlib.sha256(content).hexdigest()

        if actual != ARCHIVE_SHA256:
            raise ValueError(
                f"Temporal archive checksum mismatch: {actual}"
            )

        with np.load(
            io.BytesIO(content),
            allow_pickle=False,
        ) as z:

            self.original = z["original"]
            self.paths = z["paths"]
            self.labels = z["y"]
            self.subjects = z["subjects"]
            self.folds = z["folds"]

            mirrored = z["mirrored"]

            np.testing.assert_array_equal(
                z["mirror_labels"],
                ft.MIRROR_LABELS,
            )

            slots, shape, phase = ft.input_layout("temporal")

            np.testing.assert_array_equal(z["slots"], slots)
            np.testing.assert_array_equal(z["shape"], shape)
            np.testing.assert_array_equal(z["phase"], phase)

        if self.original.shape != (1077, ft.TEMPORAL_DIM):
            raise ValueError("Invalid archived feature shape")

        if self.original.dtype != np.uint8:
            raise ValueError("Invalid archived feature dtype")

        if len(np.unique(self.paths)) != 1077:
            raise ValueError("Duplicate training identities")

        if set(self.subjects) != set(range(1, 24)):
            raise ValueError("Unexpected training subjects")

        if set(self.folds) != set(range(8)):
            raise ValueError("Unexpected training folds")

        if int(self.original.sum()) != 7576909:
            raise ValueError("Unexpected archived spike count")

        np.testing.assert_array_equal(
            ft.mirror_temporal(self.original),
            mirrored,
        )

        self.seen = np.zeros(1077, dtype=bool)
        self.changed = 0
        self.diagnostics = []

        print("Frozen temporal archive checksum PASS")
        print("Archived input layout PASS")
        print("Archived reflection PASS")

    def select(self, fold, batch, calculated):

        idx = np.flatnonzero(self.folds == fold)

        if self.seen[idx].any():
            raise ValueError("Repeated training fold")

        np.testing.assert_array_equal(
            self.paths[idx], batch.paths
        )

        np.testing.assert_array_equal(
            self.labels[idx], batch.labels
        )

        np.testing.assert_array_equal(
            self.subjects[idx], batch.subjects
        )

        reference = self.original[idx]

        if calculated.shape != reference.shape:
            raise ValueError("Temporal feature shape mismatch")

        if calculated.dtype != reference.dtype:
            raise ValueError("Temporal feature dtype mismatch")

        mask = calculated != reference

        count = int(np.count_nonzero(mask))

        if self.changed + count > MAX_CHANGED_VALUES:
            raise ValueError(
                f"Unexpected temporal differences in fold "
                f"{batch.name}: {self.changed + count}"
            )

        for row, channel in np.argwhere(mask):

            if channel < ft.PREFIX:
                raise ValueError("Unexpected temporal prefix")

            spike = batch.spikes[row]

            frames = ft.frames_from_cache(
                spike.end_spikes,
                spike.spike_times,
                batch.lengths[row],
            )

            views = ft.motion_views(frames)

            next(views)

            transformed = dict(
                zip(ft.ARMS, views, strict=True)
            )

            raw = ft.scaled_features(
                transformed["center_scale"],
                ft.BINS,
            ).reshape(-1)

            value = float(raw[channel - ft.PREFIX])

            new = int(calculated[row, channel])
            old = int(reference[row, channel])

            distance = verify_rounding(
                value, new, old
            )

            diagnostic = {
                "recording": str(batch.paths[row]),
                "channel": int(channel),
                "calculated": new,
                "archived": old,
                "unrounded": value,
                "boundary_distance": distance,
            }

            self.diagnostics.append(diagnostic)

            print(
                "Verified rounding difference:",
                diagnostic,
                flush=True,
            )

        self.changed += count
        self.seen[idx] = True

        print(
            f"Fold {batch.name}: "
            f"verified temporal differences={count}"
        )

        return reference.copy()

    def finish(self):

        if not self.seen.all():
            raise ValueError("Incomplete archived input coverage")

        print("All 1077 training identities PASS")
        print("All eight training folds PASS")

        print(
            "Verified rounding differences:",
            self.changed,
        )

        print("Frozen temporal training counts PASS")

        return {
            "archive_sha256": ARCHIVE_SHA256,
            "rounding_tolerance": BOUNDARY_TOLERANCE,
            "changed_values": self.changed,
            "differences": self.diagnostics,
        }
