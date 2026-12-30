"""CPU replay of archived validation readouts through the inference engine."""

import argparse
import io
import sys

from dataclasses import replace
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "mirror_tta"))

import networks as net

from infer_final import (
    MODELS,
    ORIGINAL,
    ModelReadout,
    combine_models,
    read_readout,
    write_readout,
)

from final_models import (
    check_environment,
    digest,
    verify_model_weights,
)

from fusion import GRID2

from check_fusion import sha256_predictions

from analyze_errors import load_run

from tta import TAGS


def expect_rejection(name, operation):

    try:

        operation()

    except (ValueError, FloatingPointError):

        print(name, "PASS")

    else:

        raise AssertionError(
            f"Invalid input accepted by {name}"
        )


def archive_roundtrip(readout, experiment):

    stream = io.BytesIO()

    write_readout(
        stream,
        readout,
        experiment,
    )

    content = stream.getvalue()

    restored = read_readout(
        io.BytesIO(content),
        experiment,
    )

    assert restored.key == readout.key

    assert (
        restored.recording_ids
        == readout.recording_ids
    )

    assert set(restored.views) == set(readout.views)

    for key in readout.views:

        np.testing.assert_array_equal(
            restored.views[key],
            readout.views[key],
        )

    return restored, content


def check_rejections(results, experiment, archive):

    expect_rejection(
        "Missing model rejection",
        lambda: combine_models(results[:-1]),
    )

    expect_rejection(
        "Duplicate model rejection",
        lambda: combine_models(
            results + [results[0]]
        ),
    )

    changed = list(results)

    changed[0] = replace(
        changed[0],
        recording_ids=tuple(
            reversed(changed[0].recording_ids)
        ),
    )

    expect_rejection(
        "Recording order rejection",
        lambda: combine_models(changed),
    )

    regup = next(
        x for x in results
        if x.branch == "regup"
    )

    missing = dict(regup.views)

    del missing[(2, 2)]

    expect_rejection(
        "Missing Grid2 view rejection",
        lambda: replace(
            regup,
            views=missing,
        ).validate(),
    )

    temporal = next(
        x for x in results
        if x.branch == "temporal"
    )

    extra = dict(temporal.views)

    extra[(2, 0)] = extra[ORIGINAL]

    expect_rejection(
        "Unexpected temporal view rejection",
        lambda: replace(
            temporal,
            views=extra,
        ).validate(),
    )

    invalid = temporal.views[ORIGINAL].astype(
        np.float64
    ).copy()

    invalid[0, 0] = np.nan

    expect_rejection(
        "Non-finite score rejection",
        lambda: replace(
            temporal,
            views={ORIGINAL: invalid},
        ).validate(),
    )

    expect_rejection(
        "Incorrect experiment rejection",
        lambda: read_readout(
            io.BytesIO(archive),
            experiment + "_wrong",
        ),
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "validation",
        type=Path,
    )

    parser.add_argument(
        "training",
        type=Path,
    )

    args = parser.parse_args()

    print("=" * 76)
    print("FINAL EVENTPROP INFERENCE ENGINE VERIFICATION")
    print("=" * 76)

    print("Environment:", check_environment())

    selected = net.SELECTION

    expected = selected["validation"]

    assert selected["method"] == "B_center_scale"

    assert selected["official_test_accuracy"] is None

    assert selected["ridge_classifier"] is False

    assert net.CHECKPOINT == 99

    assert len(MODELS) == 6

    print()
    print("VERIFYING FINAL CHECKPOINT IDENTITIES")

    for branch, seed in MODELS:

        verify_model_weights(
            args.training,
            branch,
            seed,
        )

        print(
            f"{branch:10s} seed={seed} PASS"
        )

    manifest = (
        args.validation / "SHA256SUMS"
    )

    assert digest(manifest) == (
        selected["backup_manifest_sha256"]
    )

    files = args.validation / "files"

    spatial_root = (
        files / "dvs_countcv.L6CsR1p7"
    )

    regup_root = (
        files / "dvs_spatial.InFqjJrs"
    )

    temporal_root = (
        files
        / "dvs_geometry8.12653065"
        / "center_scale"
    )

    data, temporal = load_run(
        temporal_root
    )

    paths = data["paths"]
    y = data["y"]
    folds = data["folds"]

    assert len(paths) == 1077

    print()
    print("REPLAYING ARCHIVED VALIDATION SCORES")

    predictions = np.full(
        len(paths),
        -1,
        dtype=np.int64,
    )

    spatial_predictions = np.full_like(
        predictions,
        -1,
    )

    temporal_predictions = np.full_like(
        predictions,
        -1,
    )

    covered = np.zeros(
        len(paths),
        dtype=bool,
    )

    model_count = 0
    archive_checks = 0
    view_count = 0

    correct_by_fold = []

    for fold, tag in enumerate(TAGS):

        indices = np.flatnonzero(
            folds == fold
        )

        assert not covered[indices].any()

        ids = tuple(
            str(p) for p in paths[indices]
        )

        experiment = f"validation_{tag}"

        results = []

        for seed in net.SEEDS:

            suffix = (
                f"_seed{seed}"
                if seed == 2 or tag == "04-06"
                else ""
            )

            regup_file = (
                regup_root
                / f"regup_{tag}{suffix}"
                / "spatial_readouts.npz"
            )

            with np.load(
                regup_file,
                allow_pickle=False,
            ) as z:

                np.testing.assert_array_equal(
                    z["recording"],
                    paths[indices],
                )

                np.testing.assert_array_equal(
                    z["y"],
                    y[indices],
                )

                views = {
                    tuple(map(int, offset)): value.copy()
                    for offset, value in zip(
                        z["offsets"],
                        z["logits"],
                        strict=True,
                    )
                    if tuple(map(int, offset)) in GRID2
                }

                regup = ModelReadout(
                    "regup",
                    seed,
                    ids,
                    views,
                )

                np.testing.assert_allclose(
                    regup.reduced_scores(),
                    z["grid2"],
                    rtol=1e-12,
                    atol=1e-12,
                )

            spatial_file = (
                spatial_root
                / f"full_{tag}_seed{seed}"
                / "all_validation.npz"
            )

            with np.load(
                spatial_file,
                allow_pickle=False,
            ) as z:

                np.testing.assert_array_equal(
                    z["paths"],
                    paths[indices],
                )

                np.testing.assert_array_equal(
                    z["y"],
                    y[indices],
                )

                assert int(z["last_epoch"].item()) == 99

                spatial = ModelReadout(
                    "spatial",
                    seed,
                    ids,
                    {
                        ORIGINAL:
                        z["logits"][-1].copy()
                    },
                )

            center_scale = ModelReadout(
                "temporal",
                seed,
                ids,
                {
                    ORIGINAL:
                    temporal[seed - 1, 0, indices].copy()
                },
            )

            for result in (
                regup,
                spatial,
                center_scale,
            ):

                restored, archive = archive_roundtrip(
                    result,
                    experiment,
                )

                results.append(restored)

                archive_checks += 1

                model_count += 1

                view_count += len(restored.views)

        combined = combine_models(results)

        np.testing.assert_array_equal(
            np.asarray(combined["recording_ids"]),
            paths[indices],
        )

        predictions[indices] = (
            combined["prediction"]
        )

        spatial_predictions[indices] = (
            combined["spatial_ensemble"].argmax(axis=1)
        )

        temporal_predictions[indices] = (
            combined["temporal"].argmax(axis=1)
        )

        correct = int(
            (
                predictions[indices]
                == y[indices]
            ).sum()
        )

        correct_by_fold.append(correct)

        reference = expected["correct_by_fold"][fold]

        print(
            f"Fold {tag} "
            f"N={len(ids):3d} "
            f"Correct={correct:3d} "
            f"Reference={reference:3d} "
            f"Models={len(results)} "
            f"PASS"
        )

        assert correct == reference

        if fold == 0:

            print()
            print("CHECKING INVALID INPUT REJECTION")

            check_rejections(
                results,
                experiment,
                archive,
            )

            reversed_result = combine_models(
                list(reversed(results))
            )

            np.testing.assert_array_equal(
                combined["prediction"],
                reversed_result["prediction"],
            )

            print("Model ordering independence PASS")
            print()

        covered[indices] = True

    assert covered.all()

    assert np.all(predictions >= 0)

    correct = int(
        (predictions == y).sum()
    )

    spatial_correct = int(
        (spatial_predictions == y).sum()
    )

    temporal_correct = int(
        (temporal_predictions == y).sum()
    )

    prediction_hash = sha256_predictions(
        predictions
    )

    assert model_count == 48

    assert archive_checks == 48

    assert view_count == 176

    assert correct_by_fold == expected["correct_by_fold"]

    assert spatial_correct == 1003

    assert temporal_correct == 1035

    assert correct == 1045

    assert prediction_hash == (
        expected["prediction_sha256"]
    )

    print()
    print("=" * 76)
    print("FINAL INFERENCE ENGINE CPU VERIFICATION")
    print("=" * 76)

    print("Archived validation models:", model_count)
    print("Archive roundtrip checks:", archive_checks)
    print("Model-view groups:", view_count)

    print("Recordings:", len(paths))
    print("Spatial ensemble correct:", spatial_correct)
    print("Temporal ensemble correct:", temporal_correct)
    print("Final correct:", correct)
    print("Final errors:", len(paths) - correct)

    print(
        "Validation accuracy:",
        f"{100 * correct / len(paths):.8f}%",
    )

    print("Prediction SHA256:", prediction_hash)

    print("All recording predictions reproduced PASS")
    print("All validation folds PASS")
    print("All archive roundtrip checks PASS")
    print("All rejection checks PASS")

    print("GPU compilation: NO")
    print("New GPU inference: NO")
    print("New training: NO")
    print("Official test accessed: NO")

    print("STAGE 4.1.3 CPU VERIFICATION PASS")


if __name__ == "__main__":
    main()
