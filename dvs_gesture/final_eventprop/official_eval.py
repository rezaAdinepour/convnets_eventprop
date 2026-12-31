"""Frozen six-model EventProp evaluation for DVS Gesture."""

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tempfile

from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

from official_inputs import (
    ARCHIVES,
    TEST_SIZE,
    encode_official,
    unpack_batch,
    verified_records,
    verify_input_configuration,
    require,
    section,
)

import networks as net

from final_models import (
    TRAINING_COMMIT,
    WEIGHT_MANIFEST_SHA256,
    check_environment,
    verify_model_weights,
)

from full_runs import (
    SELECTION_SHA256,
    run_name,
)

from infer_final import (
    MODELS,
    ModelReadout,
    combine_models,
    expected_offsets,
    predict_model,
    read_readout,
    write_readout,
)

from tonic.datasets import DVSGesture


N_CLASSES = 11

INPUT_FILE = "official_inputs.npz"

PREDICTION_FILE = "frozen_predictions.json"

METRICS_FILE = "official_metrics.json"


def sha256(content):

    return hashlib.sha256(content).hexdigest()


def json_bytes(value):

    return (
        json.dumps(
            value,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        ) + "\n"
    ).encode()


def checksum_path(path):

    return path.with_name(path.name + ".sha256")


def seal_existing(path, expected):

    require(
        path.is_file() and not path.is_symlink(),
        f"Invalid output file {path}",
    )

    actual = sha256(path.read_bytes())

    require(
        actual == expected,
        f"Output checksum mismatch: {path.name}",
    )

    with checksum_path(path).open("x") as stream:

        stream.write(
            f"{actual}  {path.name}\n"
        )

    return actual


def save_new(path, content):

    require(
        not path.exists()
        and not checksum_path(path).exists(),
        f"Existing output protected: {path.name}",
    )

    with path.open("xb") as stream:
        stream.write(content)

    return seal_existing(
        path,
        sha256(content),
    )


def read_verified(path):

    require(
        path.is_file()
        and not path.is_symlink()
        and checksum_path(path).is_file()
        and not checksum_path(path).is_symlink(),
        f"Incomplete archive: {path.name}",
    )

    content = path.read_bytes()

    expected = (
        f"{sha256(content)}  {path.name}\n"
    )

    require(
        checksum_path(path).read_text() == expected,
        f"Checksum verification failed: {path.name}",
    )

    return content


def verify_training(training):

    verify_input_configuration()

    require(
        (training / "source_commit.txt").read_text().strip()
        == TRAINING_COMMIT,
        "Unexpected final training source",
    )

    require(
        (training / "job_id.txt").read_text().strip()
        == "12655519",
        "Unexpected training experiment",
    )

    require(
        len(MODELS) == 6
        and net.CHECKPOINT == 99
        and net.SEEDS == (1, 2),
        "Unexpected model configuration",
    )

    require(
        net.SELECTION["method"] == "B_center_scale",
        "Unexpected fusion method",
    )

    require(
        net.SELECTION["learning_rule"] == "EventProp",
        "Incorrect learning algorithm",
    )

    require(
        net.SELECTION["official_test_accuracy"] is None,
        "Model selection has been altered",
    )

    for branch, seed in MODELS:

        directory = verify_model_weights(
            training,
            branch,
            seed,
        )

        require(
            (directory / "FINAL_VERIFIED").read_text().strip()
            == "PASS",
            f"Unverified model: {directory.name}",
        )

        print(
            f"{branch:10s} seed={seed} "
            f"checkpoint={net.CHECKPOINT} PASS"
        )

    print("All six final model identities PASS")
    print("All 18 final checkpoint weights PASS")


def inference_context(run):

    content = read_verified(run / INPUT_FILE)

    ids, spikes, lengths = unpack_batch(content)

    commit = (
        run / "source_commit.txt"
    ).read_text().strip()

    require(
        re.fullmatch(r"[0-9a-f]{40}", commit) is not None,
        "Invalid evaluation source commit",
    )

    metadata = {
        "schema": 1,
        "experiment": run.name,
        "source_commit": commit,
        "training_commit": TRAINING_COMMIT,
        "training_job": "12655519",
        "selection_sha256": SELECTION_SHA256,
        "weight_manifest_sha256": WEIGHT_MANIFEST_SHA256,
        "test_archive_sha256": ARCHIVES["test"]["sha256"],
        "input_sha256": sha256(content),
        "method": net.SELECTION["method"],
        "checkpoint": net.CHECKPOINT,
        "models": [
            run_name(branch, seed)
            for branch, seed in MODELS
        ],
        "recordings": TEST_SIZE,
        "classes": N_CLASSES,
    }

    identity = sha256(json_bytes(metadata))

    return metadata, identity, ids, spikes, lengths


def store_model(run, identity, result):

    result.validate()

    stream = io.BytesIO()

    write_readout(
        stream,
        result,
        identity,
    )

    content = stream.getvalue()

    restored = read_readout(
        io.BytesIO(content),
        identity,
    )

    require(
        restored.key == result.key
        and restored.recording_ids == result.recording_ids,
        "Readout identity mismatch",
    )

    for offset in result.views:

        np.testing.assert_array_equal(
            restored.views[offset],
            result.views[offset],
        )

    destination = (
        run / f"{run_name(*result.key)}.npz"
    )

    digest = save_new(destination, content)

    print(
        f"Saved {destination.name} SHA256={digest}",
        flush=True,
    )


def gpu_worker(training, run):

    task = int(os.environ["SLURM_ARRAY_TASK_ID"])

    require(
        0 <= task < len(MODELS),
        "Invalid GPU array task",
    )

    branch, seed = MODELS[task]

    destination = (
        run / f"{run_name(branch, seed)}.npz"
    )

    require(
        not destination.exists()
        and not checksum_path(destination).exists(),
        "GPU prediction archive already exists",
    )

    metadata, identity, ids, spikes, lengths = (
        inference_context(run)
    )

    print("Task:", task)
    print("Branch:", branch)
    print("Seed:", seed)
    print("Experiment identity:", identity)
    print("Recordings:", len(ids))
    print("Input SHA256:", metadata["input_sha256"])

    result = predict_model(
        training,
        branch,
        seed,
        ids,
        spikes,
        lengths,
    )

    require(
        result.key == (branch, seed)
        and result.recording_ids == ids,
        "Unexpected GPU result identity",
    )

    store_model(run, identity, result)

    print("Official labels loaded: NO")
    print("Training performed: NO")
    print("OFFICIAL GPU MODEL PASS")


def freeze_predictions(run, metadata, identity, ids):

    require(
        len(ids) == TEST_SIZE
        and len(set(ids)) == TEST_SIZE,
        "Invalid recording identities",
    )

    results = []
    hashes = {}

    groups = 0

    for branch, seed in MODELS:

        name = run_name(branch, seed)

        path = run / f"{name}.npz"

        content = read_verified(path)

        result = read_readout(
            io.BytesIO(content),
            identity,
        )

        require(
            result.key == (branch, seed),
            f"Incorrect model identity: {name}",
        )

        require(
            result.recording_ids == ids,
            f"Recording order mismatch: {name}",
        )

        groups += len(result.views)

        hashes[name] = sha256(content)

        results.append(result)

        print(
            f"{name:18s} "
            f"Views={len(result.views)} "
            f"N={len(ids)} PASS"
        )

    require(
        groups == 22,
        "Incorrect model-view count",
    )

    combined = combine_models(results)

    require(
        combined["recording_ids"] == ids,
        "Fusion recording identity mismatch",
    )

    scores = combined["scores"]
    prediction = combined["prediction"]

    require(
        scores.shape == (TEST_SIZE, N_CLASSES)
        and np.isfinite(scores).all(),
        "Invalid fused scores",
    )

    require(
        prediction.shape == (TEST_SIZE,),
        "Invalid final prediction shape",
    )

    np.testing.assert_array_equal(
        prediction,
        scores.argmax(axis=1),
    )

    document = {
        "protocol": metadata,
        "experiment_identity": identity,
        "readout_sha256": hashes,
        "recording_ids": list(ids),
        "scores": scores.tolist(),
        "predictions": prediction.tolist(),
    }

    content = json_bytes(document)

    digest = save_new(
        run / PREDICTION_FILE,
        content,
    )

    require(
        read_verified(run / PREDICTION_FILE) == content,
        "Frozen prediction archive verification failed",
    )

    print()
    print("Models:", len(results))
    print("Model-view groups:", groups)
    print("Recording-view predictions:", groups * len(ids))
    print("Fused score shape:", scores.shape)
    print("Labels included in prediction file: NO")
    print("Prediction SHA256:", digest)
    print("PREDICTION FREEZE PASS")

    return digest


def load_frozen(run, metadata, identity, ids, seal):

    require(
        re.fullmatch(r"[0-9a-f]{64}", seal) is not None,
        "Invalid prediction seal",
    )

    content = read_verified(run / PREDICTION_FILE)

    require(
        sha256(content) == seal,
        "Frozen prediction seal mismatch",
    )

    saved = json.loads(content)

    require(
        set(saved) == {
            "protocol",
            "experiment_identity",
            "readout_sha256",
            "recording_ids",
            "scores",
            "predictions",
        },
        "Unexpected prediction archive schema",
    )

    require(
        saved["protocol"] == metadata
        and saved["experiment_identity"] == identity,
        "Frozen experiment mismatch",
    )

    require(
        tuple(saved["recording_ids"]) == ids,
        "Frozen recording identities changed",
    )

    expected_hashes = {}

    for branch, seed in MODELS:

        name = run_name(branch, seed)

        content = read_verified(
            run / f"{name}.npz"
        )

        expected_hashes[name] = sha256(content)

    require(
        expected_hashes == saved["readout_sha256"],
        "A model prediction archive has changed",
    )

    scores = np.asarray(
        saved["scores"], dtype=np.float64
    )

    predictions = np.asarray(
        saved["predictions"]
    )

    require(
        scores.shape == (TEST_SIZE, N_CLASSES)
        and np.isfinite(scores).all(),
        "Invalid frozen scores",
    )

    require(
        predictions.shape == (TEST_SIZE,)
        and predictions.dtype.kind in "iu"
        and np.all(predictions >= 0)
        and np.all(predictions < N_CLASSES),
        "Invalid frozen predictions",
    )

    np.testing.assert_array_equal(
        scores.argmax(axis=1),
        predictions,
    )

    return predictions.astype(np.int64)


def align_labels(records, ids):

    mapping = {}

    for key, relative, _ in records:

        match = re.fullmatch(
            r"user([0-9]{2})_[^/]+/([0-9]+)\.npy",
            relative,
        )

        require(
            match is not None,
            "Unexpected official recording path",
        )

        subject = int(match.group(1))
        label = int(match.group(2))

        require(
            subject in ARCHIVES["test"]["subjects"],
            "Non-test subject encountered",
        )

        require(
            0 <= label < N_CLASSES,
            "Invalid gesture class",
        )

        require(
            key not in mapping,
            "Duplicate label identity",
        )

        mapping[key] = (label, subject)

    require(
        len(ids) == TEST_SIZE
        and len(set(ids)) == TEST_SIZE
        and set(mapping) == set(ids),
        "Prediction and label identities differ",
    )

    y = np.asarray(
        [mapping[key][0] for key in ids],
        dtype=np.int64,
    )

    subjects = np.asarray(
        [mapping[key][1] for key in ids],
        dtype=np.int64,
    )

    require(
        set(subjects) == ARCHIVES["test"]["subjects"],
        "Missing official test subjects",
    )

    counts = np.bincount(y, minlength=N_CLASSES)

    np.testing.assert_array_equal(
        counts,
        np.full(N_CLASSES, 24, dtype=np.int64),
    )

    return y, subjects


def calculate_metrics(y, predictions, subjects):

    y = np.asarray(y)

    predictions = np.asarray(predictions)

    subjects = np.asarray(subjects)

    require(
        y.shape == predictions.shape == subjects.shape
        == (TEST_SIZE,),
        "Metric input size mismatch",
    )

    require(
        y.dtype.kind in "iu"
        and predictions.dtype.kind in "iu",
        "Labels and predictions must be integers",
    )

    require(
        np.all((y >= 0) & (y < N_CLASSES))
        and np.all(
            (predictions >= 0)
            & (predictions < N_CLASSES)
        ),
        "Invalid metric class",
    )

    matrix = np.zeros(
        (N_CLASSES, N_CLASSES),
        dtype=np.int64,
    )

    np.add.at(
        matrix,
        (y, predictions),
        1,
    )

    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)

    tp = np.diag(matrix).astype(np.float64)

    require(
        np.all(support > 0),
        "Missing ground-truth class",
    )

    precision = np.divide(
        tp,
        predicted,
        out=np.zeros(N_CLASSES, dtype=np.float64),
        where=predicted > 0,
    )

    recall = tp / support

    f1 = np.divide(
        2.0 * tp,
        support + predicted,
        out=np.zeros(N_CLASSES, dtype=np.float64),
        where=(support + predicted) > 0,
    )

    correct = int(np.count_nonzero(y == predictions))

    require(
        int(matrix.sum()) == TEST_SIZE
        and int(np.trace(matrix)) == correct,
        "Confusion matrix consistency failure",
    )

    per_class = []

    for index in range(N_CLASSES):

        per_class.append({
            "class": index,
            "name": DVSGesture.classes[index],
            "support": int(support[index]),
            "correct": int(tp[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
        })

    per_subject = []

    for subject in sorted(set(map(int, subjects))):

        mask = subjects == subject

        total = int(mask.sum())

        right = int(
            np.count_nonzero(
                y[mask] == predictions[mask]
            )
        )

        per_subject.append({
            "subject": subject,
            "correct": right,
            "total": total,
            "accuracy_percent": 100.0 * right / total,
        })

    require(
        sum(row["total"] for row in per_subject)
        == TEST_SIZE,
        "Subject total mismatch",
    )

    require(
        sum(row["correct"] for row in per_subject)
        == correct,
        "Subject accuracy mismatch",
    )

    return {
        "recordings": TEST_SIZE,
        "correct": correct,
        "errors": TEST_SIZE - correct,
        "accuracy_percent": 100.0 * correct / TEST_SIZE,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy_percent":
            float(100.0 * recall.mean()),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_convention":
            "rows=true, columns=predicted",
        "per_class": per_class,
        "per_subject": per_subject,
    }


def score_official(run, data_root, seal):

    destination = run / METRICS_FILE

    require(
        not destination.exists()
        and not checksum_path(destination).exists(),
        "Existing official evaluation protected",
    )

    metadata, identity, ids, _, _ = (
        inference_context(run)
    )

    predictions = load_frozen(
        run,
        metadata,
        identity,
        ids,
        seal,
    )

    print("Frozen predictions verified PASS")
    print("All prediction archive hashes PASS")

    section("LOADING OFFICIAL LABELS")

    y, subjects = align_labels(
        verified_records(data_root, "test"),
        ids,
    )

    print("Official label alignment PASS")
    print("Official subjects:", sorted(set(map(int, subjects))))

    metrics = calculate_metrics(
        y,
        predictions,
        subjects,
    )

    errors = []

    for index in np.flatnonzero(y != predictions):

        errors.append({
            "recording_id": ids[index],
            "subject": int(subjects[index]),
            "true": int(y[index]),
            "predicted": int(predictions[index]),
        })

    require(
        len(errors) == metrics["errors"],
        "Error identity count mismatch",
    )

    report = {
        "protocol": metadata,
        "prediction_sha256": seal,
        "software": check_environment(),
        "metrics": metrics,
        "incorrect_recordings": errors,
        "recording_ids": list(ids),
        "true_labels": y.tolist(),
        "predicted_labels": predictions.tolist(),
        "subjects": subjects.tolist(),
    }

    content = json_bytes(report)

    report_digest = save_new(
        destination,
        content,
    )

    section("OFFICIAL DVS GESTURE TEST RESULTS")

    print("Learning rule: EventProp")
    print("Method:", metadata["method"])
    print("Models:", len(MODELS))
    print("Checkpoint:", net.CHECKPOINT)
    print("Recordings:", TEST_SIZE)
    print("Correct:", metrics["correct"])
    print("Errors:", metrics["errors"])

    print(
        "Test accuracy:",
        f"{metrics['accuracy_percent']:.8f}%",
    )

    print(
        "Balanced accuracy:",
        f"{metrics['balanced_accuracy_percent']:.8f}%",
    )

    for key in (
        "macro_precision",
        "macro_recall",
        "macro_f1",
    ):

        print(
            f"{key}: {metrics[key]:.8f}"
        )

    section("PER-CLASS RESULTS")

    for row in metrics["per_class"]:

        print(
            f"{row['class']:2d} "
            f"{row['name']:22s} "
            f"Correct={row['correct']:2d}/{row['support']} "
            f"P={row['precision']:.4f} "
            f"R={row['recall']:.4f} "
            f"F1={row['f1']:.4f}"
        )

    section("PER-SUBJECT RESULTS")

    for row in metrics["per_subject"]:

        print(
            f"Subject {row['subject']:02d} "
            f"Correct={row['correct']}/{row['total']} "
            f"Accuracy={row['accuracy_percent']:.4f}%"
        )

    section("CONFUSION MATRIX")

    print("Rows = actual class")
    print("Columns = predicted class")

    print(
        np.asarray(metrics["confusion_matrix"])
    )

    print()
    print("Prediction SHA256:", seal)
    print("Metrics SHA256:", report_digest)
    print("Report:", destination)
    print("New training: NO")
    print("OFFICIAL TEST EVALUATION COMPLETE")


def expect_rejection(name, operation):

    try:

        operation()

    except (ValueError, FileNotFoundError):

        print(name, "PASS")

    else:

        raise AssertionError(
            f"Unexpected acceptance: {name}"
        )


def check_local(training):

    section("VERIFYING FINAL MODEL CONFIGURATION")

    verify_training(training)

    section("SYNTHETIC EVALUATION VERIFICATION")

    ids = tuple(
        f"{i:064x}"
        for i in range(TEST_SIZE)
    )

    y = np.arange(TEST_SIZE, dtype=np.int64) % N_CLASSES

    subjects = (
        24 + np.arange(TEST_SIZE, dtype=np.int64) // 44
    )

    predictions = y.copy()

    predictions[y == 0] = 1

    logits = np.eye(
        N_CLASSES, dtype=np.float64
    )[predictions]

    records = [
        (
            ids[i],
            f"user{subjects[i]:02d}_synthetic{i // 11}/"
            f"{y[i]}.npy",
            b"",
        )
        for i in range(TEST_SIZE)
    ]

    expected_matrix = (
        np.eye(N_CLASSES, dtype=np.int64) * 24
    )

    expected_matrix[0, 0] = 0
    expected_matrix[0, 1] = 24

    metadata = {
        "fixture": "synthetic",
        "recordings": TEST_SIZE,
        "classes": N_CLASSES,
    }

    identity = sha256(json_bytes(metadata))

    with tempfile.TemporaryDirectory(
        prefix="dvs_eval_check_"
    ) as temporary:

        run = Path(temporary)

        for branch, seed in MODELS:

            views = {
                offset: logits.copy()
                for offset in expected_offsets(branch)
            }

            result = ModelReadout(
                branch,
                seed,
                ids,
                views,
            )

            store_model(
                run,
                identity,
                result,
            )

        print("Six synthetic model archives PASS")

        seal = freeze_predictions(
            run,
            metadata,
            identity,
            ids,
        )

        restored = load_frozen(
            run,
            metadata,
            identity,
            ids,
            seal,
        )

        np.testing.assert_array_equal(
            restored, predictions
        )

        print("Known synthetic predictions PASS")

        invalid_seal = (
            ("f" if seal[0] != "f" else "0")
            + seal[1:]
        )

        expect_rejection(
            "Incorrect prediction seal rejection",
            lambda: load_frozen(
                run,
                metadata,
                identity,
                ids,
                invalid_seal,
            ),
        )

        expect_rejection(
            "Incorrect recording order rejection",
            lambda: load_frozen(
                run,
                metadata,
                identity,
                tuple(reversed(ids)),
                seal,
            ),
        )

        expect_rejection(
            "Existing file protection",
            lambda: save_new(
                run / PREDICTION_FILE,
                b"invalid",
            ),
        )

        aligned_y, aligned_subjects = align_labels(
            reversed(records),
            ids,
        )

        np.testing.assert_array_equal(
            aligned_y, y
        )

        np.testing.assert_array_equal(
            aligned_subjects, subjects
        )

        print("Reversed label order alignment PASS")

        expect_rejection(
            "Missing label rejection",
            lambda: align_labels(
                records[:-1], ids
            ),
        )

        expect_rejection(
            "Duplicate label rejection",
            lambda: align_labels(
                records + [records[0]], ids
            ),
        )

        invalid_subject = list(records)

        invalid_subject[0] = (
            ids[0],
            "user01_synthetic/0.npy",
            b"",
        )

        expect_rejection(
            "Training subject leakage rejection",
            lambda: align_labels(
                invalid_subject, ids
            ),
        )

        metrics = calculate_metrics(
            aligned_y,
            restored,
            aligned_subjects,
        )

        np.testing.assert_array_equal(
            metrics["confusion_matrix"],
            expected_matrix,
        )

        require(
            metrics["correct"] == 240
            and metrics["errors"] == 24,
            "Synthetic accuracy mismatch",
        )

        np.testing.assert_allclose(
            metrics["accuracy_percent"],
            100.0 * 240 / 264,
        )

        np.testing.assert_allclose(
            metrics["macro_precision"],
            9.5 / 11,
        )

        np.testing.assert_allclose(
            metrics["macro_recall"],
            10.0 / 11,
        )

        np.testing.assert_allclose(
            metrics["macro_f1"],
            29.0 / 33,
        )

        np.testing.assert_allclose(
            metrics["balanced_accuracy_percent"],
            metrics["accuracy_percent"],
        )

        require(
            len(metrics["per_subject"]) == 6,
            "Unexpected synthetic subject count",
        )

        for row in metrics["per_subject"]:

            require(
                row["total"] == 44
                and row["correct"] == 40,
                "Incorrect subject metrics",
            )

        require(
            len(metrics["per_class"]) == N_CLASSES,
            "Incorrect class metrics",
        )

        print("Known accuracy calculation PASS")
        print("Macro precision PASS")
        print("Macro recall PASS")
        print("Macro F1 PASS")
        print("Balanced accuracy PASS")
        print("Confusion matrix orientation PASS")
        print("Per-class metrics PASS")
        print("Per-subject metrics PASS")
        print("Zero predicted-class handling PASS")

    section("LOCAL EVALUATION ENGINE VERIFICATION")

    print("Synthetic recording count:", TEST_SIZE)
    print("Models:", len(MODELS))
    print("Model-view groups: 22")
    print("Synthetic predictions verified PASS")
    print("Prediction freezing PASS")
    print("Prediction checksum protection PASS")
    print("Recording identity alignment PASS")
    print("Invalid input rejection PASS")
    print("Official test recordings accessed: NO")
    print("Official test labels accessed: NO")
    print("GPU inference performed: NO")
    print("Training performed: NO")
    print("OFFICIAL EVALUATION ENGINE LOCAL CHECK PASS")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=(
            "check",
            "encode",
            "worker",
            "freeze",
            "score",
        ),
    )

    parser.add_argument(
        "training",
        type=Path,
    )

    parser.add_argument("--run", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seal")

    args = parser.parse_args()

    training = args.training.resolve()

    if args.mode == "check":

        check_local(training)
        return

    require(
        bool(os.environ.get("SLURM_JOB_ID")),
        "Official evaluation requires Slurm",
    )

    require(
        args.run is not None
        and args.run.is_dir(),
        "Missing official experiment directory",
    )

    run = args.run.resolve()

    verify_training(training)

    if args.mode in ("encode", "score"):

        require(
            args.data is not None,
            "Missing dataset directory",
        )

    if args.mode == "encode":

        digest = encode_official(
            args.data,
            run,
        )

        seal_existing(
            run / INPUT_FILE,
            digest,
        )

        print("OFFICIAL INPUT ARCHIVE SEALED")

    elif args.mode == "worker":

        gpu_worker(training, run)

    elif args.mode == "freeze":

        metadata, identity, ids, _, _ = (
            inference_context(run)
        )

        freeze_predictions(
            run,
            metadata,
            identity,
            ids,
        )

    elif args.mode == "score":

        require(
            args.seal is not None,
            "A previously recorded prediction SHA256 is required",
        )

        score_official(
            run,
            args.data,
            args.seal,
        )


if __name__ == "__main__":
    main()
