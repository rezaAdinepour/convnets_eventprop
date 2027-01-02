"""Paired single ConvSNN EventProp development experiment."""

import argparse
import json
import os
import sys

from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import smoke as engine


EPOCHS = 100
SEED = 1

SMOKE_ORDER_HASH = (
    "24fa20fcd5189925d13573f41005b3e3"
    "99ac92ede196379fe92e7b414308dd63"
)

SMOKE_INITIAL = {
    "conv1": (
        "2431d1956291623a5bfbe089deb51b97"
        "ade85ac33482d945c42071b616f97a5e"
    ),
    "output": (
        "ee7dc9afae7403748c76cc4a769d99be"
        "4d96fbc863fe0848fcb9383ccf3eee29"
    ),
}


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72, flush=True)


def select_checkpoint(history):

    return min(
        history,
        key=lambda row: (
            -row["validation_correct"],
            row["validation_ce"],
            row["epoch"],
        ),
    )


def check_selection():

    rows = [
        {
            "epoch": 0,
            "validation_correct": 135,
            "validation_ce": 0.1,
        },
        {
            "epoch": 1,
            "validation_correct": 137,
            "validation_ce": 0.3,
        },
        {
            "epoch": 2,
            "validation_correct": 137,
            "validation_ce": 0.2,
        },
        {
            "epoch": 3,
            "validation_correct": 137,
            "validation_ce": 0.2,
        },
    ]

    assert select_checkpoint(rows)["epoch"] == 2

    print("Checkpoint selection test PASS")


def verify_plan(data):

    section("100-EPOCH TRAINING CONFIGURATION")

    assert engine.EPOCHS == EPOCHS
    assert engine.SEED == SEED
    assert engine.worker.BATCH == 32
    assert engine.worker.LR == 0.001
    assert engine.worker.T == 128

    orders = engine.epoch_orders(data)

    assert orders.shape == (100, 1868)

    first_two = engine.digest(orders[:2])

    assert first_two == SMOKE_ORDER_HASH, first_two

    print("First two smoke permutations PASS")
    print("All 100 training permutations PASS")

    print("Full order SHA256:", engine.digest(orders))

    train = data["train"]
    validation = data["validation"]

    assert len(train) == 1868
    assert len(validation) == 143

    assert not np.intersect1d(
        train, validation
    ).size

    batches = (
        len(train) + engine.worker.BATCH - 1
    ) // engine.worker.BATCH

    assert batches == 59

    for arm in engine.ARMS:

        q, y, split, users, paths, layout = (
            engine.prepare(data, arm)
        )

        assert q.shape == (2011, 20528)

        assert int((split == 0).sum()) == 1868
        assert int((split == 1).sum()) == 143

        assert set(users[train]) == set(range(1, 21))
        assert set(users[validation]) == {21, 22, 23}

        print()
        print("Representation:", arm)
        print("Epochs:", EPOCHS)
        print("Training seed:", SEED)
        print("Encoding seed:", engine.inputs.SEED)
        print("Training samples:", len(train))
        print("Validation samples:", len(validation))
        print("Batch size:", engine.worker.BATCH)
        print("Batches per epoch:", batches)
        print("Learning rate:", engine.worker.LR)
        print("Simulation steps:", engine.worker.T)
        print("Input buffer:", engine.BUFFERS[arm])
        print("Trainable weights:", sum(engine.SIZES.values()))
        print("Input SHA256:", engine.digest(q))
        print("Configuration PASS")

    check_selection()

    return engine.digest(orders)


def verify_full_training(folder, arm, order_hash):

    section("VERIFYING ALL 100 TRAINING EPOCHS")

    report = json.loads(
        (folder / "verified.json").read_text()
    )

    summary = json.loads(
        (folder / "summary.json").read_text()
    )

    history = json.loads(
        (folder / "metrics.json").read_text()
    )

    assert report["arm"] == arm
    assert report["epochs"] == EPOCHS
    assert report["seed"] == SEED
    assert report["order_sha256"] == order_hash
    assert report["reload_pass"] is True
    assert report["official_test_used"] is False

    assert len(history) == EPOCHS
    assert history == summary["epochs"]

    initial_match = (
        report["initial_weights"] == SMOKE_INITIAL
    )

    print("Matches smoke initial weights:", initial_match)

    for layer, size in engine.SIZES.items():

        previous = None
        changed_epochs = 0

        for epoch in ["initial", *range(EPOCHS)]:

            file = (
                folder / "checkpoints"
                / f"{epoch}-{layer}-weight.npy"
            )

            weights = np.load(
                file,
                allow_pickle=False,
            ).ravel()

            assert weights.size == size
            assert np.isfinite(weights).all()

            if previous is not None:
                if np.any(previous != weights):
                    changed_epochs += 1

            previous = weights

        assert changed_epochs > 0

        print(
            f"{layer}: 101 checkpoint files PASS, "
            f"updated epochs={changed_epochs}"
        )

    for epoch, row in enumerate(history):

        assert row["epoch"] == epoch
        assert row["train_total"] == 1868
        assert row["validation_total"] == 143

        assert np.isfinite(row["train_ce"])
        assert np.isfinite(row["validation_ce"])

        with np.load(
            folder / f"validation_{epoch}.npz",
            allow_pickle=False,
        ) as archive:

            logits = archive["logits"]
            labels = archive["labels"]

            assert logits.shape == (143, 11)
            assert labels.shape == (143,)
            assert np.isfinite(logits).all()

            correct = int(
                (logits.argmax(1) == labels).sum()
            )

            assert correct == row["validation_correct"]

            ce = engine.worker.cross_entropy(
                logits, labels
            )

            np.testing.assert_allclose(
                ce,
                row["validation_ce"],
                rtol=1e-9,
                atol=1e-10,
            )

    best = select_checkpoint(history)
    final = history[-1]

    selected = {
        "representation": arm,
        "training_seed": SEED,
        "epochs": EPOCHS,
        "best_epoch": best["epoch"] + 1,
        "checkpoint_index": best["epoch"],
        "validation_correct": best["validation_correct"],
        "validation_total": 143,
        "validation_accuracy": (
            best["validation_correct"] / 143
        ),
        "validation_ce": best["validation_ce"],
        "final_validation_accuracy": (
            final["validation_correct"] / 143
        ),
        "initial_matches_smoke": initial_match,
        "final_checkpoint_reload_pass": True,
        "selected_checkpoint_reload_verified": (
            best["epoch"] == EPOCHS - 1
        ),
        "official_test_used": False,
        "ensemble": False,
        "cross_validation": False,
        "tta": False,
    }

    with (folder / "selection.json").open("x") as file:
        json.dump(selected, file, indent=2)

    section("SINGLE MODEL VALIDATION RESULTS")

    print("Representation:", arm)
    print("Best epoch:", selected["best_epoch"])
    print("Checkpoint index:", best["epoch"])
    print("Correct:", best["validation_correct"], "/ 143")

    print(
        "Best validation accuracy:",
        f"{100 * selected['validation_accuracy']:.6f}%"
    )

    print(
        "Final validation accuracy:",
        f"{100 * selected['final_validation_accuracy']:.6f}%"
    )

    print("All 100 validation archives PASS")
    print("All 202 checkpoint files PASS")
    print("Official test accessed: NO")
    print("FULL TRAINING VERIFICATION PASS")


def main():

    if not __debug__:
        raise RuntimeError("Assertions must be enabled")

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=("check", "temporal", "combined"),
    )

    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)

    args = parser.parse_args()

    engine.EPOCHS = EPOCHS

    engine.verify_environment()

    data = engine.inputs.load_data(args.archive)

    order_hash = verify_plan(data)

    if args.mode == "check":

        engine.check(data)

        section("FINAL 100-EPOCH PREFLIGHT")

        print("Independent training runs: 2")
        print("Epochs per run: 100")
        print("Total training epochs: 200")
        print("Trainable weights per model: 343808")
        print("Training batches per model: 5900")
        print("Checkpoint weights per model: 202")
        print("Minimum correct for above 95%: 136/143")
        print("Official test accessed: NO")
        print("GPU compilation: NO")
        print("Training performed: NO")
        print("SINGLE EVENTPROP 100-EPOCH PREFLIGHT PASS")

        return

    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Training requires Slurm")

    if args.output is None:
        parser.error("--output is required for training")

    destination = args.output.resolve()

    engine.train(data, args.mode, destination)

    verify_full_training(
        destination / f"{args.mode}_21-23",
        args.mode,
        order_hash,
    )


if __name__ == "__main__":
    main()
