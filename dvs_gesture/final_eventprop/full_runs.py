"""Final EventProp training plan and execution controller."""

import argparse
import hashlib
import json
import os
import subprocess
import sys

from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import networks as net

from train_final import (
    EXPECTED_SAMPLES,
    learning_rate,
    checkpoint_weights,
)

from check_networks import EXPECTED_WEIGHTS

from training_reference import ARCHIVE_SHA256


TASKS = (
    ("regup", 1),
    ("regup", 2),
    ("temporal", 1),
    ("temporal", 2),
    ("spatial", 1),
    ("spatial", 2),
)

SELECTION_SHA256 = (
    "256dc57a2ca2a95c5c360ea09530eace"
    "4ab19aa9553f5e7a6903eaead40187d9"
)

TRAINER_SHA256 = (
    "948d775b4d5f86fe70c638521dfaf4ad"
    "4ea74bb9a53b053bcd20efb5c8b233af"
)


def digest(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def load_json(path):

    return json.loads(Path(path).read_text())


def run_name(branch, seed):

    return f"{branch}_seed{seed}"


def verify_protocol():

    if not __debug__:
        raise RuntimeError("Assertions must be enabled")

    assert digest(HERE / "selection.json") == SELECTION_SHA256

    assert digest(HERE / "train_final.py") == TRAINER_SHA256

    net.verify_settings()

    assert len(TASKS) == 6

    assert set(TASKS) == {
        (branch, seed)
        for branch in net.BRANCHES
        for seed in net.SEEDS
    }

    assert net.EPOCHS == 100
    assert net.CHECKPOINT == 99
    assert net.SEEDS == (1, 2)

    assert net.SELECTION["official_test_accuracy"] is None


def plan():

    verify_protocol()

    print("=" * 72)
    print("FINAL EVENTPROP TRAINING PLAN")
    print("=" * 72)

    total_epochs = 0
    total_weights = 0
    total_batches = 0

    for task, (branch, seed) in enumerate(TASKS):

        options = net.training_options(branch, seed)

        samples = EXPECTED_SAMPLES[branch]

        batch = net.BATCH_SIZES[branch]

        batches = (samples + batch - 1) // batch

        weights = sum(
            EXPECTED_WEIGHTS[branch].values()
        )

        assert options["seed"] == seed
        assert options["batch_size"] == batch
        assert options["frozen"] == ()

        assert options["example_timesteps"] == (
            net.TIMESTEPS[branch]
        )

        rates = np.asarray([
            learning_rate(branch, epoch)
            for epoch in range(net.EPOCHS)
        ])

        assert np.isfinite(rates).all()
        assert np.all(rates > 0)

        if branch == "regup":

            np.testing.assert_allclose(
                rates[:5],
                [
                    0.0024,
                    0.0048,
                    0.0072,
                    0.0096,
                    0.012,
                ],
            )

            assert np.all(np.diff(rates[5:]) < 0)

        else:

            np.testing.assert_allclose(
                rates, 0.001
            )

        total_weights += weights
        total_epochs += net.EPOCHS
        total_batches += batches * net.EPOCHS

        print()
        print(f"Task {task}: {run_name(branch, seed)}")
        print("  Epochs:", net.EPOCHS)
        print("  Training recordings: 1077")
        print("  Training samples:", samples)
        print("  Batch size:", batch)
        print("  Batches per epoch:", batches)
        print("  Trainable weights:", weights)
        print("  Simulation steps:", net.TIMESTEPS[branch])
        print(f"  First LR: {rates[0]:.10f}")
        print(f"  Last LR:  {rates[-1]:.10f}")
        print("  Configuration PASS")

    assert total_epochs == 600
    assert total_weights == 1779424
    assert total_batches == 34000

    print()
    print("=" * 72)
    print("FINAL TRAINING PLAN VERIFIED")
    print("=" * 72)
    print("Models:", len(TASKS))
    print("Training epochs:", total_epochs)
    print("Training batches:", total_batches)
    print("Trainable weights:", total_weights)
    print("Final checkpoint index:", net.CHECKPOINT)
    print("Official test accessed: NO")
    print("Training performed: NO")
    print("ALL SIX CONFIGURATIONS PASS")


def verify_run(root, branch, seed, epochs):

    folder = root / run_name(branch, seed)

    cfg = load_json(folder / "config.json")

    report = load_json(folder / "reload.json")

    history = [
        json.loads(line)
        for line in (
            folder / "metrics.jsonl"
        ).read_text().splitlines()
    ]

    assert (folder / "COMPLETE").read_text().strip() == "PASS"

    assert cfg["branch"] == branch
    assert cfg["seed"] == seed
    assert cfg["epochs"] == epochs
    assert cfg["schedule_epochs"] == 100
    assert cfg["training_recordings"] == 1077

    assert cfg["training_subjects"] == list(
        range(1, 24)
    )

    assert cfg["training_samples"] == EXPECTED_SAMPLES[branch]

    assert cfg["official_test_used"] is False
    assert cfg["probe_source"] == "training_only"

    assert cfg["selection_sha256"] == SELECTION_SHA256
    assert cfg["training_source_sha256"] == TRAINER_SHA256

    assert cfg["source_commit"] == (
        root / "source_commit.txt"
    ).read_text().strip()

    assert cfg["weight_sizes"] == EXPECTED_WEIGHTS[branch]

    expected_options = json.loads(
        json.dumps(net.training_options(branch, seed))
    )

    assert cfg["eventprop"] == expected_options

    assert len(history) == epochs

    for index, row in enumerate(history):

        assert row["epoch"] == index
        assert row["train_total"] == EXPECTED_SAMPLES[branch]

        assert 0 <= row["train_correct"] <= row["train_total"]

        assert np.isfinite(row["forward_cross_entropy"])
        assert row["forward_cross_entropy"] >= 0

        np.testing.assert_allclose(
            row["train_accuracy"],
            row["train_correct"] / row["train_total"],
        )

        np.testing.assert_allclose(
            row["learning_rate"],
            learning_rate(branch, index),
            rtol=1e-6,
        )

    assert report["passed"] is True
    assert report["changed_predictions"] == 0
    assert report["probe_recordings"] == 32
    assert report["checkpoint"] == epochs - 1
    assert report["branch"] == branch
    assert report["seed"] == seed

    sizes = EXPECTED_WEIGHTS[branch]

    cp = folder / "checkpoints"

    initial = checkpoint_weights(cp, "initial", sizes)

    final = checkpoint_weights(cp, epochs - 1, sizes)

    for layer in sizes:

        assert np.any(initial[layer] != final[layer])

        change = report["weight_changes"][layer]

        assert np.isfinite(change)
        assert change > 0

    with np.load(
        folder / "reload.npz", allow_pickle=False
    ) as z:

        assert z["original"].shape == (32, 11)
        assert z["reloaded"].shape == (32, 11)

        assert np.isfinite(z["original"]).all()
        assert np.isfinite(z["reloaded"]).all()

        np.testing.assert_array_equal(
            z["original"].argmax(1),
            z["reloaded"].argmax(1),
        )

    if branch == "temporal":

        reference = load_json(
            folder / "temporal_reference.json"
        )

        assert reference["archive_sha256"] == ARCHIVE_SHA256

        assert reference["changed_values"] in (0, 1)

    print(
        f"{folder.name} "
        f"Epochs={epochs} "
        f"Train={history[-1]['train_accuracy'] * 100:.4f}% "
        f"CE={history[-1]['forward_cross_entropy']:.6f} "
        f"Reload=PASS Weights=PASS",
        flush=True,
    )


def verify_smoke(root):

    verify_protocol()

    assert digest(
        root / "temporal_training.npz"
    ) == ARCHIVE_SHA256

    for branch in net.BRANCHES:

        folder = root / run_name(branch, 1)

        assert (
            folder / "SMOKE_VERIFIED"
        ).read_text().strip() == "PASS"

        verify_run(root, branch, 1, 2)

    print("ALL THREE PREVIOUS SMOKE RUNS VERIFIED")


def worker(task, root):

    verify_protocol()

    branch, seed = TASKS[task]

    output = root / run_name(branch, seed)

    if output.exists():
        raise FileExistsError(output)

    archive = root / "temporal_training.npz"

    assert digest(archive) == ARCHIVE_SHA256

    print("=" * 72)
    print("FINAL EVENTPROP TRAINING")
    print("=" * 72)

    print("Task:", task)
    print("Branch:", branch)
    print("Seed:", seed)
    print("Epochs:", net.EPOCHS)
    print("Output:", output)

    environment = os.environ.copy()

    environment["DVS_TEMPORAL_ARCHIVE"] = str(archive)

    command = [
        sys.executable,
        "-I",
        "-B",
        "-u",
        str(HERE / "train_final.py"),
        branch,
        "--data",
        os.environ["DVS_GESTURE_DATA"],
        "--cache",
        os.environ["DVS_GESTURE_CACHE"],
        "--location",
        "artemis",
        "--mode",
        "full",
        "--seed",
        str(seed),
        "--output",
        str(output),
    ]

    subprocess.run(
        command,
        env=environment,
        check=True,
    )

    verify_run(
        root, branch, seed, net.EPOCHS
    )

    with (output / "FINAL_VERIFIED").open("x") as f:
        f.write("PASS\n")

    print("FINAL EVENTPROP MODEL VERIFIED")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=("plan", "smoke", "worker", "verify"),
    )

    parser.add_argument("--root", type=Path)

    parser.add_argument(
        "--task", type=int, choices=range(6)
    )

    args = parser.parse_args()

    if args.mode == "plan":

        plan()
        return

    if args.root is None:
        parser.error("--root is required")

    root = args.root.resolve()

    if args.mode == "smoke":

        verify_smoke(root)

    elif args.mode == "worker":

        if args.task is None:
            parser.error("--task is required")

        if not os.environ.get("SLURM_JOB_ID"):
            parser.error("Slurm allocation required")

        worker(args.task, root)

    elif args.mode == "verify":

        verify_protocol()

        for branch, seed in TASKS:

            verify_run(
                root, branch, seed, net.EPOCHS
            )

            assert (
                root / run_name(branch, seed)
                / "FINAL_VERIFIED"
            ).read_text().strip() == "PASS"

        print("ALL SIX FINAL EVENTPROP MODELS VERIFIED")


if __name__ == "__main__":
    main()
