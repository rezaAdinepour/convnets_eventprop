"""Two-epoch single ConvSNN EventProp smoke experiment."""

import argparse
import contextlib
import hashlib
import json
import os
import sys
import tempfile

from pathlib import Path
from importlib.metadata import version

import numpy as np


HERE = Path(__file__).resolve().parent
DVS = HERE.parent

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(DVS / "mirror_tta"))

import inputs
import mirror_worker as worker


ARMS = ("temporal", "combined")

EPOCHS = 2
SEED = 1

HASHES = {
    "temporal":
        "ae88e54c1044fae44fa4c58fc6c9268e"
        "7ae9885e5e1d571654bb17f2fd7950d3",
    "combined":
        "010b4df811639545cb20cbfdb67bc335"
        "fa559dbea376832746fbcb19dcf81795",
}

BUFFERS = {
    "temporal": 293344,
    "combined": 377568,
}

SIZES = {
    "conv1": 340992,
    "output": 2816,
}


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72, flush=True)


def digest(array):
    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes()
    ).hexdigest()


def verify_environment():

    section("EVENTPROP ENVIRONMENT")

    versions = {
        name: version(name)
        for name in ("ml_genn", "pygenn", "numpy")
    }

    print("Versions:", versions)

    assert versions == {
        "ml_genn": "3.0.0",
        "pygenn": "5.5.0",
        "numpy": "2.5.5",
    }

    assert worker.T == 128
    assert worker.WINDOW == 96
    assert worker.BATCH == 32
    assert worker.FILTERS == 16
    assert worker.RING == 260
    assert worker.LR == 0.001
    assert inputs.SEED == SEED

    assert hashlib.sha256(
        Path(worker.__file__).read_bytes()
    ).hexdigest() == (
        "76581c8e889c41889abbc7f887c2ed8a"
        "4df532fc24676adc7b6d2b552c213504"
    )

    assert hashlib.sha256(
        (DVS / "model.py").read_bytes()
    ).hexdigest() == (
        "2e8f5b467e7cfba38ed0bda214d8f4b7"
        "d9c1af132860d7efd3d471fec772a292"
    )

    print("Original EventProp worker PASS")
    print("Original model source PASS")
    print("Training hyperparameters PASS")


def prepare(data, arm):

    if arm not in ARMS:
        raise ValueError(arm)

    q = data[arm]
    y = data["labels"]
    users = data["subjects"]
    paths = data["paths"]

    slots = data["slots"]
    shape = data["shape"]

    split = (users >= 21).astype(np.int64)

    tr = np.flatnonzero(split == 0)
    va = np.flatnonzero(split == 1)

    np.testing.assert_array_equal(
        tr, data["train"]
    )

    np.testing.assert_array_equal(
        va, data["validation"]
    )

    assert len(tr) == 1868
    assert len(va) == 143

    assert set(users[tr]) == set(range(1, 21))
    assert set(users[va]) == {21, 22, 23}

    assert set(paths[tr]).isdisjoint(paths[va])

    assert q.shape == (2011, 20528)
    assert q.dtype == np.uint8
    assert shape == (4, 4, 2368)

    assert digest(q) == HASHES[arm]

    maximum = int(q.sum(axis=1).max())

    assert maximum * worker.BATCH == BUFFERS[arm]

    if arm == "temporal":
        assert not q[:, :3152].any()
    else:
        assert np.all(q[:, :3152].sum(axis=1) > 0)

    phase = np.random.default_rng(1).random(
        int(np.prod(shape))
    )

    np.testing.assert_array_equal(
        phase, data["phase"]
    )

    return q, y, split, users, paths, (slots, shape)


def epoch_orders(data):

    tr = data["train"]

    orders = np.stack([
        tr[
            np.random.default_rng(
                SEED + 1000 + epoch
            ).permutation(len(tr))
        ]
        for epoch in range(EPOCHS)
    ])

    for order in orders:

        np.testing.assert_array_equal(
            np.sort(order), tr
        )

        assert not np.intersect1d(
            order, data["validation"]
        ).size

    return orders


def inspect_architecture(arm):
    """Build exactly one network in a fresh Python process."""

    import networks

    if arm not in ARMS:
        raise ValueError(arm)

    network = networks.build_network(
        "temporal", BUFFERS[arm]
    )

    populations = network.populations

    assert len(populations) == 3

    assert tuple(populations[0].shape) == (4, 4, 2368)
    assert tuple(populations[1].shape) == (256,)
    assert tuple(populations[2].shape) == (11,)

    assert populations[0].neuron.max_spikes == BUFFERS[arm]

    sizes = networks.weight_sizes(network)

    options = networks.training_options(
        "temporal", SEED
    )

    return sizes, options, os.getpid()


def check(data):

    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    section("VERIFYING TWO INDEPENDENT TRAINING RUNS")

    for arm in ARMS:

        q, y, split, users, paths, layout = prepare(
            data, arm
        )

        with ProcessPoolExecutor(
            max_workers=1,
            mp_context=get_context("spawn")
        ) as executor:

            sizes, options, pid = executor.submit(
                inspect_architecture, arm
            ).result()

        print("Isolated architecture process:", pid)

        assert pid != os.getpid()

        assert sizes == SIZES, (
            f"{arm}: expected {SIZES}, observed {sizes}"
        )

        assert options["batch_size"] == 32
        assert options["example_timesteps"] == 128
        assert options["learning_rate"] == 0.001
        assert options["max_spikes"] == 260
        assert options["grad_limit"] == 200.0

        print("\nRepresentation:", arm)
        print("Training seed:", SEED)
        print("Epochs:", EPOCHS)
        print("Train:", int((split == 0).sum()))
        print("Validation:", int((split == 1).sum()))
        print("Shape:", layout[1])
        print("Weight sizes:", sizes)
        print("Total weights:", sum(sizes.values()))
        print("Input capacity:", BUFFERS[arm])
        print("Input hash:", digest(q))
        print("Training configuration PASS")

    section("PAIRED EXPERIMENT VERIFICATION")

    temporal = prepare(data, "temporal")
    combined = prepare(data, "combined")

    for i in (1, 2, 3, 4):

        np.testing.assert_array_equal(
            temporal[i], combined[i]
        )

    np.testing.assert_array_equal(
        temporal[0][:, 3152:],
        combined[0][:, 3152:]
    )

    orders = epoch_orders(data)

    for epoch, order in enumerate(orders):
        print(
            f"Epoch {epoch + 1} order SHA256:",
            digest(order)
        )

    print("Identical training labels PASS")
    print("Identical training subjects PASS")
    print("Identical validation recordings PASS")
    print("Identical planned permutations PASS")
    print("Identical temporal features PASS")
    print("Initial weights comparison: AFTER GPU RUNS")
    print("GPU compilation: NO")
    print("Official test accessed: NO")
    print("Training performed: NO")

    section("SINGLE EVENTPROP TRAINER PREFLIGHT PASS")


def verify_output(folder, arm, data):

    config = json.loads(
        (folder / "config.json").read_text()
    )

    summary = json.loads(
        (folder / "summary.json").read_text()
    )

    assert config["representation"] == arm
    assert config["seed"] == SEED
    assert config["epochs"] == EPOCHS
    assert config["input_buffer"] == BUFFERS[arm]
    assert config["validation_subjects"] == [21, 22, 23]

    assert summary["input_verification"]
    assert summary["weight_updates"]
    assert summary["reload_pass"]
    assert summary["changed_predictions"] == 0

    history = summary["epochs"]

    assert len(history) == EPOCHS

    for epoch, row in enumerate(history):

        assert row["epoch"] == epoch
        assert row["train_total"] == 1868
        assert row["validation_total"] == 143

        assert np.isfinite(row["train_ce"])
        assert np.isfinite(row["validation_ce"])

        assert row["mean_hidden_spikes"] > 0

        with np.load(
            folder / f"validation_{epoch}.npz",
            allow_pickle=False
        ) as z:

            va = data["validation"]

            np.testing.assert_array_equal(
                z["labels"], data["labels"][va]
            )

            np.testing.assert_array_equal(
                z["paths"].astype(str),
                data["paths"][va].astype(str)
            )

            logits = z["logits"]

            assert logits.shape == (143, 11)
            assert np.isfinite(logits).all()

            correct = int(
                (logits.argmax(1) == z["labels"]).sum()
            )

            assert correct == row["validation_correct"]

    with np.load(
        folder / "encoding.npz",
        allow_pickle=False
    ) as z:

        np.testing.assert_array_equal(
            z["train_indices"], data["train"]
        )

        np.testing.assert_array_equal(
            z["validation_indices"], data["validation"]
        )

        np.testing.assert_array_equal(
            z["slots"], data["slots"]
        )

        np.testing.assert_array_equal(
            z["phase"], data["phase"]
        )

    initial_hashes = {}

    for layer, size in SIZES.items():

        values = []

        for epoch in ("initial", 0, 1):

            path = (
                folder / "checkpoints"
                / f"{epoch}-{layer}-weight.npy"
            )

            w = np.load(
                path, allow_pickle=False
            ).ravel()

            assert w.size == size
            assert np.isfinite(w).all()

            values.append(w)

        assert np.any(values[0] != values[1])
        assert np.any(values[1] != values[2])

        initial_hashes[layer] = digest(values[0])

        print(
            f"{layer} initial SHA256:",
            initial_hashes[layer]
        )

        print(f"{layer} weight updates PASS")

    report = {
        "arm": arm,
        "seed": SEED,
        "epochs": EPOCHS,
        "input_sha256": HASHES[arm],
        "initial_weights": initial_hashes,
        "order_sha256": digest(epoch_orders(data)),
        "training_count": 1868,
        "validation_count": 143,
        "reload_pass": True,
        "official_test_used": False,
    }

    with (folder / "verified.json").open("x") as f:
        json.dump(report, f, indent=2)

    print("Single model smoke verification PASS")


def train(data, arm, destination):

    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU training requires Slurm")

    destination = Path(destination).resolve()

    assert destination.is_dir()

    folder = destination / f"{arm}_21-23"

    if folder.exists():
        raise FileExistsError(folder)

    dataset = prepare(data, arm)

    os.environ["DVS_ROOT"] = str(DVS)

    worker.ROOT = destination
    worker.SEED = SEED
    worker.EPOCHS = EPOCHS
    worker.TASKS = [(arm, 1)]
    worker.FOLD_NAMES = {1: "21-23"}

    worker.load_data = lambda kind: dataset
    worker.make_layout = lambda kind, geometry: geometry

    print("Representation:", arm)
    print("Destination:", folder)
    print("Learning rule: EventProp")
    print("Epochs:", EPOCHS)

    with tempfile.TemporaryDirectory(
        prefix="dvs_single_smoke_",
        dir="/tmp"
    ) as tmp:

        print("Node-local compilation:", tmp)

        with contextlib.chdir(tmp):
            worker.worker(0)

    verify_output(folder, arm, data)


def main():

    if not __debug__:
        raise RuntimeError("Assertions must be enabled")

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=("check", "temporal", "combined")
    )

    parser.add_argument("archive", type=Path)

    parser.add_argument("--output", type=Path)

    args = parser.parse_args()

    verify_environment()

    data = inputs.load_data(args.archive)

    if args.mode == "check":
        check(data)
        return

    if args.output is None:
        parser.error("--output is required for GPU training")

    train(data, args.mode, args.output)


if __name__ == "__main__":
    main()
