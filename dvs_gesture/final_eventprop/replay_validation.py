"""Reproduce the selected EventProp validation ensemble from archived scores."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mirror_tta"))

from analyze_errors import CLASSES, load_run
from tta import TAGS, unit


SOURCE_COMMIT = "49f3fe90286a06b822875159c75a006f0ee6a6a8"

MANIFEST_HASH = (
    "ecf0e107d520c407e512d9c69766838f"
    "cec78b0a8ce5dd45501babaec23682c9"
)

EXPECTED_FOLDS = [150, 150, 142, 87, 150, 138, 88, 140]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(root):
    manifest = root / "SHA256SUMS"

    assert digest(manifest) == MANIFEST_HASH

    rows = manifest.read_text().splitlines()

    assert len(rows) == 1024

    for row in rows:
        expected, name = row.split(maxsplit=1)
        path = root / "files" / name

        assert path.is_file(), path
        assert not path.is_symlink(), path
        assert digest(path) == expected, path

    print("All 1024 backup files verified")


def check_weights(folder, layers):
    for layer in layers:
        path = folder / "checkpoints" / f"99-{layer}-weight.npy"

        w = np.load(path, allow_pickle=False)

        assert w.size > 0
        assert np.isfinite(w).all(), path

    return len(layers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backup", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()

    if not __debug__:
        raise RuntimeError("Verification requires enabled assertions")

    root = args.backup.resolve()

    print("NumPy:", np.__version__)
    print("Backup:", root)

    verify_manifest(root)

    files = root / "files"
    geometry = files / "dvs_geometry8.12653065"
    temporal = geometry / "center_scale"
    spatial = files / "dvs_countcv.L6CsR1p7"

    protocol = json.loads(
        (geometry / "protocol.json").read_text()
    )

    assert protocol["source_commit"] == SOURCE_COMMIT
    assert not protocol["official_test_used"]
    assert protocol["primary_checkpoint"] == 99

    data, raw = load_run(temporal)

    y = data["y"]
    paths = data["paths"]
    folds = data["folds"]
    subjects = data["subjects"]

    assert len(y) == 1077
    assert len(set(paths)) == 1077

    np.testing.assert_array_equal(
        np.unique(subjects), np.arange(1, 24)
    )

    print("1077 recordings verified")
    print("23 training subjects verified")

    with np.load(
        spatial / "inputs" / "multiscale_scores.npz",
        allow_pickle=False
    ) as z:

        for key, expected in (
            ("y", y),
            ("paths", paths),
            ("subjects", subjects),
            ("fold", folds)
        ):
            np.testing.assert_array_equal(z[key], expected)

        grid = z["eventprop"].astype(np.float64)

    assert grid.shape == (1077, 11)
    assert np.isfinite(grid).all()
    assert int((grid.argmax(1) == y).sum()) == 977

    regup_runs = {}

    for config_path in files.glob(
        "dvs_gesture_*_regup_*/run_config.json"
    ):
        cfg = json.loads(config_path.read_text())

        assert cfg["epochs"] == 100
        assert cfg["crop_ms"] == 4000
        assert cfg["encoding"] == "evdownsampling"
        assert not cfg["train_all"]

        key = (tuple(sorted(cfg["val_subjects"])), cfg["seed"])

        assert key not in regup_runs

        regup_runs[key] = config_path.parent

    assert len(regup_runs) == 16

    full = np.full((1077, 11), np.nan)
    weights = 0

    for f, tag in enumerate(TAGS):

        va = folds == f
        tr = ~va

        held = tuple(map(int, np.unique(subjects[va])))

        assert set(subjects[tr]).isdisjoint(subjects[va])
        assert set(paths[tr]).isdisjoint(paths[va])

        values = []

        for seed in (1, 2):

            regup = regup_runs[(held, seed)]

            weights += check_weights(
                regup,
                ("conv1", "conv2", "conv3", "hidden", "output")
            )

            coactivity = spatial / f"full_{tag}_seed{seed}"

            motion = (
                temporal / "source"
                / f"mirror_{tag}_seed{seed}"
            )

            for folder, kind in (
                (coactivity, "full"),
                (motion, "mirror")
            ):

                assert (folder / "COMPLETE").is_file()

                cfg = json.loads(
                    (folder / "config.json").read_text()
                )

                summary = json.loads(
                    (folder / "summary.json").read_text()
                )

                assert cfg["seed"] == seed
                assert cfg["fold"] == f
                assert cfg["epochs"] == 100
                assert cfg["representation"] == kind
                assert tuple(cfg["validation_subjects"]) == held

                assert summary["reload_pass"]
                assert summary["weight_updates"]
                assert summary["input_verification"]

                weights += check_weights(
                    folder, ("conv1", "output")
                )

            with np.load(
                coactivity / "all_validation.npz",
                allow_pickle=False
            ) as z:

                np.testing.assert_array_equal(z["y"], y[va])
                np.testing.assert_array_equal(z["paths"], paths[va])

                assert int(z["last_epoch"]) == 99

                logits = z["logits"][-1].astype(np.float64)

                assert logits.shape == (int(va.sum()), 11)
                assert np.isfinite(logits).all()

                values.append(logits)

        full[va] = unit((values[0] + values[1]) / 2.0)

        print(
            f"Fold {tag} "
            f"N={int(va.sum())} "
            "six model checkpoints PASS"
        )

    assert weights == 144
    assert np.isfinite(full).all()

    print("Selected models: 48")
    print("Selected checkpoint weights: 144")

    B = unit(unit(grid) + full)

    np.testing.assert_allclose(
        B, data["B"], rtol=1e-9, atol=1e-10
    )

    assert int((B.argmax(1) == y).sum()) == 1003

    print("Spatial ensemble reconstruction PASS")

    T = unit(raw[:, 0].mean(axis=0))

    assert int((T.argmax(1) == y).sum()) == 1035

    final = B + T

    prediction = final.argmax(1)

    repeat = (
        B + unit(raw[:, 2].mean(axis=0))
    ).argmax(1)

    np.testing.assert_array_equal(prediction, repeat)

    correct = prediction == y

    per_fold = [
        int(correct[folds == f].sum())
        for f in range(8)
    ]

    assert per_fold == EXPECTED_FOLDS
    assert int(correct.sum()) == 1045

    audit_file = root / "audit_12654307.txt"

    assert digest(audit_file) == (
        "96caa9be9d5549f3359eca8d80c0620a"
        "150677dcb17aefccff8d8e482b2c9d14"
    )

    recorded_errors = set(
        re.findall(
            r"^(\S+\.npy)\s+True=(\w+)\s+Pred=(\w+)",
            audit_file.read_text(),
            re.MULTILINE
        )
    )

    reproduced_errors = {
        (str(paths[i]), CLASSES[y[i]], CLASSES[prediction[i]])
        for i in np.flatnonzero(~correct)
    }

    assert len(recorded_errors) == 32
    assert reproduced_errors == recorded_errors

    print("All 32 error identities reproduced")
    print("Repeated prediction agreement PASS")

    selection = {
        "schema_version": 1,
        "dataset": "DVS Gesture",
        "method": "B_center_scale",
        "learning_rule": "EventProp",
        "source_commit": SOURCE_COMMIT,
        "backup_manifest_sha256": MANIFEST_HASH,
        "validation": {
            "protocol": "8-fold subject-independent",
            "training_subjects": list(range(1, 24)),
            "recordings": 1077,
            "correct": 1045,
            "errors": 32,
            "accuracy_percent": round(100 * 1045 / 1077, 8),
            "correct_by_fold": per_fold,
            "checkpoint_index": 99,
            "training_epochs": 100,
            "training_seeds": [1, 2],
            "encoding_seed": 1,
            "prediction_sha256": hashlib.sha256(
                prediction.astype("<i4").tobytes()
            ).hexdigest()
        },
        "preprocessing": {
            "encoding": "evdownsampling",
            "crop_ms": 4000,
            "evd_parameters": [420.0, 16.0, 1.2]
        },
        "branches": {
            "regup": {
                "channels": [24, 24, 16],
                "hidden_size": 512,
                "batch_size": 16,
                "learning_rate": 0.012,
                "inference": "weighted Grid2"
            },
            "spatial": {
                "representation": "full",
                "input_shape": [4, 4, 3152],
                "timesteps": 128,
                "input_window": 96,
                "filters": 16,
                "batch_size": 32,
                "learning_rate": 0.001
            },
            "temporal": {
                "representation": "center_scale",
                "input_shape": [4, 4, 2368],
                "timesteps": 128,
                "input_window": 96,
                "filters": 16,
                "batch_size": 32,
                "learning_rate": 0.001,
                "bin_ms": 20,
                "lags_ms": [20, 80, 160],
                "mirror_training": True,
                "mirror_inference": False
            }
        },
        "fusion": {
            "normalization": "row_centered_L2",
            "spatial": "unit(unit(mean_grid2) + unit(mean_full))",
            "final": "spatial + unit(mean_center_scale_original)"
        },
        "ridge_classifier": False,
        "official_test_used_for_this_validation": False,
        "official_test_accuracy": None
    }

    destination = HERE / "selection.json"

    if args.record:
        with destination.open("x") as fp:
            json.dump(selection, fp, indent=2)
            fp.write("\n")

        print("New selection.json created")

    saved = json.loads(destination.read_text())

    assert saved == selection

    print("\n" + "=" * 70)
    print("FINAL VALIDATION VERIFICATION")
    print("=" * 70)

    print("Grid2:          977/1077")
    print("Spatial B:     1003/1077")
    print("Center Scale:  1035/1077")
    print("Final:         1045/1077")
    print("Errors:        32")
    print("Accuracy:      97.02878366%")
    print("Prediction SHA256:",
          selection["validation"]["prediction_sha256"])

    print("Selection SHA256:", digest(destination))

    print("New training: NO")
    print("GPU inference: NO")
    print("Official test data accessed: NO")
    print("STAGE 1 VALIDATION PASS")


if __name__ == "__main__":
    main()
