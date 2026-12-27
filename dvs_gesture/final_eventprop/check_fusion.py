"""Check score fusion against all eight archived validation folds."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "mirror_tta"))

from fusion import GRID2, fuse, grid2
from analyze_errors import load_run
from tta import TAGS, unit as reference_unit


def sha256_predictions(predictions):
    return hashlib.sha256(
        predictions.astype("<i4").tobytes()
    ).hexdigest()


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("backup", type=Path)
    args = parser.parse_args()

    if not __debug__:
        raise RuntimeError("Assertions must be enabled")

    selection = json.loads(
        (HERE / "selection.json").read_text()
    )

    assert selection["method"] == "B_center_scale"

    files = args.backup.resolve() / "files"

    regup = files / "dvs_spatial.InFqjJrs"
    counts = files / "dvs_countcv.L6CsR1p7"

    temporal = (
        files / "dvs_geometry8.12653065" / "center_scale"
    )

    data, raw = load_run(temporal)

    y = data["y"]
    paths = data["paths"]
    folds = data["folds"]

    expected = selection["validation"]

    reference_scores = (
        data["B"] + reference_unit(raw[:, 0].mean(axis=0))
    )

    reference = reference_scores.argmax(1)

    assert sha256_predictions(reference) == (
        expected["prediction_sha256"]
    )

    print("Frozen validation identity PASS")

    predictions = np.full(len(y), -1, dtype=np.int64)
    spatial_predictions = np.full_like(predictions, -1)
    temporal_predictions = np.full_like(predictions, -1)

    fold_counts = []
    grid_checks = 0

    print("\nChecking all six models per fold")

    for f, tag in enumerate(TAGS):

        idx = np.flatnonzero(folds == f)
        ids = tuple(paths[idx])

        runs = {}

        for seed in (1, 2):

            suffix = (
                f"_seed{seed}"
                if seed == 2 or tag == "04-06"
                else ""
            )

            regup_file = (
                regup
                / f"regup_{tag}{suffix}"
                / "spatial_readouts.npz"
            )

            with np.load(
                regup_file, allow_pickle=False
            ) as z:

                np.testing.assert_array_equal(
                    z["recording"], paths[idx]
                )

                np.testing.assert_array_equal(
                    z["y"], y[idx]
                )

                np.testing.assert_array_equal(
                    z["users"], data["subjects"][idx]
                )

                offsets = z["offsets"]
                logits = z["logits"]

                views = {
                    tuple(map(int, offset)): value
                    for offset, value in zip(
                        offsets, logits, strict=True
                    )
                    if tuple(map(int, offset)) in GRID2
                }

                combined = grid2(views)

                np.testing.assert_allclose(
                    combined,
                    z["grid2"],
                    atol=1e-12,
                    rtol=1e-12
                )

                grid_checks += 1

                runs[("regup", seed)] = (ids, combined)

            spatial_file = (
                counts / f"full_{tag}_seed{seed}"
                / "all_validation.npz"
            )

            with np.load(
                spatial_file, allow_pickle=False
            ) as z:

                np.testing.assert_array_equal(
                    z["paths"], paths[idx]
                )

                np.testing.assert_array_equal(
                    z["y"], y[idx]
                )

                assert int(z["last_epoch"]) == 99

                runs[("spatial", seed)] = (
                    ids,
                    z["logits"][-1]
                )

            runs[("temporal", seed)] = (
                ids,
                raw[seed - 1, 0, idx]
            )

        result = fuse(runs)

        predictions[idx] = result["prediction"]

        spatial_predictions[idx] = (
            result["spatial_ensemble"].argmax(1)
        )

        temporal_predictions[idx] = (
            result["temporal"].argmax(1)
        )

        correct = int(
            (predictions[idx] == y[idx]).sum()
        )

        changed = int(
            (predictions[idx] != reference[idx]).sum()
        )

        fold_counts.append(correct)

        print(
            f"Fold {tag} "
            f"N={len(idx):3d} "
            f"Correct={correct:3d} "
            f"Reference={expected['correct_by_fold'][f]:3d} "
            f"Changed={changed}"
        )

        if f == 0:

            invalid = dict(runs)

            invalid[("temporal", 2)] = (
                ids[::-1],
                runs[("temporal", 2)][1]
            )

            try:
                fuse(invalid)
            except ValueError:
                print("Recording mismatch rejection PASS")
            else:
                raise AssertionError(
                    "Recording mismatch was accepted"
                )

    assert grid_checks == 16
    assert np.all(predictions >= 0)

    correct = int((predictions == y).sum())

    changed = np.flatnonzero(
        predictions != reference
    )

    print("\n" + "=" * 65)
    print("INDEPENDENT FUSION RESULTS")
    print("=" * 65)

    print("Grid2 reconstructions:", grid_checks)
    print("Spatial B:", int((spatial_predictions == y).sum()))
    print("Temporal:", int((temporal_predictions == y).sum()))
    print("Correct:", correct)
    print("Errors:", len(y) - correct)
    print("Accuracy:", f"{100 * correct / len(y):.8f}%")
    print("Changed predictions:", len(changed))
    print("Prediction SHA256:", sha256_predictions(predictions))

    if len(changed):

        for i in changed:

            print(
                f"{paths[i]} "
                f"True={y[i]} "
                f"Reference={reference[i]} "
                f"New={predictions[i]}"
            )

        raise RuntimeError(
            "Fusion differs from the selected validation predictions"
        )

    assert correct == expected["correct"]
    assert fold_counts == expected["correct_by_fold"]

    assert sha256_predictions(predictions) == (
        expected["prediction_sha256"]
    )

    print("All predictions reproduced PASS")
    print("Official test data accessed: NO")
    print("New GPU inference: NO")
    print("STAGE 2.1 FUSION PASS")


if __name__ == "__main__":
    main()
