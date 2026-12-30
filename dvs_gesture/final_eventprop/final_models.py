"""Restore verified final EventProp models for inference."""

import argparse
import hashlib
import sys

from importlib.metadata import version
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import networks as net

from check_networks import (
    EXPECTED_WEIGHTS,
    EXPECTED_TOTALS,
    check_weights,
)

from full_runs import (
    verify_protocol,
    verify_run,
    run_name,
)


TRAINING_COMMIT = "e4125cbcc6d068eecc38f89482ecf11e6699780a"

WEIGHT_MANIFEST_SHA256 = "c6d4420a05f44081d443c68effae0c7a5ec74e5ef7262b65cac00f15c2b4ae19"


def digest(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def check_environment():

    packages = {
        name: version(name)
        for name in ("ml_genn", "pygenn", "numpy")
    }

    expected = {
        "ml_genn": "3.0.0",
        "pygenn": "5.5.0",
        "numpy": "2.5.5",
    }

    if packages != expected:

        raise RuntimeError(
            f"Unexpected software versions {packages}"
        )

    verify_protocol()

    return packages


def weight_manifest():

    path = HERE / "final_weights.sha256"

    if digest(path) != WEIGHT_MANIFEST_SHA256:

        raise ValueError(
            "Final weight manifest checksum mismatch"
        )

    manifest = {}

    for line in path.read_text().splitlines():

        checksum, name = line.split(maxsplit=1)

        if name in manifest:

            raise ValueError(
                f"Duplicate weight entry {name}"
            )

        manifest[name] = checksum

    expected = {
        f"{branch}_seed{seed}/checkpoints/99-{layer}-weight.npy"
        for branch in net.BRANCHES
        for seed in net.SEEDS
        for layer in EXPECTED_WEIGHTS[branch]
    }

    if set(manifest) != expected:

        raise ValueError(
            "Unexpected checkpoint file list"
        )

    if len(manifest) != 18:

        raise ValueError(
            "Expected exactly 18 checkpoint weight files"
        )

    return manifest


def verify_model_weights(root, branch, seed):

    root = Path(root).resolve()

    if branch not in net.BRANCHES:
        raise ValueError(f"Invalid branch {branch}")

    if seed not in net.SEEDS:
        raise ValueError(f"Invalid seed {seed}")

    manifest = weight_manifest()

    name = run_name(branch, seed)

    sizes = EXPECTED_WEIGHTS[branch]

    for layer in sizes:

        relative = (
            f"{name}/checkpoints/99-{layer}-weight.npy"
        )

        path = root / relative

        if not path.is_file() or path.is_symlink():

            raise FileNotFoundError(path)

        if digest(path) != manifest[relative]:

            raise ValueError(
                f"Checkpoint checksum mismatch {path}"
            )

    return root / name


def load_final_model(
    root,
    branch,
    seed,
    input_buffer=None,
):

    check_environment()

    directory = verify_model_weights(
        root,
        branch,
        seed,
    )

    if input_buffer is None:

        input_buffer = (
            net.ARCHIVED_INPUT_BUFFERS[branch]
        )

    if not isinstance(
        input_buffer, (int, np.integer)
    ):

        raise TypeError(
            "Input buffer must be an integer"
        )

    if input_buffer <= 0:

        raise ValueError(
            "Invalid input buffer"
        )

    network = net.build_network(
        branch,
        int(input_buffer),
    )

    sizes = net.weight_sizes(network)

    if sizes != EXPECTED_WEIGHTS[branch]:

        raise ValueError(
            "Unexpected network weight sizes"
        )

    if sum(sizes.values()) != EXPECTED_TOTALS[branch]:

        raise ValueError(
            "Unexpected network weight count"
        )

    loaded = check_weights(
        network,
        directory,
        branch,
    )

    if loaded != len(sizes):

        raise ValueError(
            "Incomplete checkpoint restoration"
        )

    if tuple(network.populations[0].shape) != (
        net.SHAPES[branch]
    ):

        raise ValueError(
            "Network input shape mismatch"
        )

    if tuple(network.populations[-1].shape) != (11,):

        raise ValueError(
            "Network output shape mismatch"
        )

    for connection in network.connections:

        weight = connection.connectivity.weight

        if not isinstance(weight, np.ndarray):

            raise TypeError(
                f"Unloaded connection {connection.name}"
            )

        if not np.isfinite(weight).all():

            raise FloatingPointError(
                f"Invalid weights {connection.name}"
            )

    return network


def check_probe_alignment(root, branch, seed):

    directory = root / run_name(branch, seed)

    reference = root / "regup_seed1" / "reload.npz"

    with np.load(
        reference,
        allow_pickle=False,
    ) as z:

        reference_paths = z["paths"].copy()
        reference_labels = z["labels"].copy()

    with np.load(
        directory / "reload.npz",
        allow_pickle=False,
    ) as z:

        assert len(z["paths"]) == 32

        assert len(np.unique(z["paths"])) == 32

        np.testing.assert_array_equal(
            z["paths"],
            reference_paths,
        )

        np.testing.assert_array_equal(
            z["labels"],
            reference_labels,
        )

        np.testing.assert_array_equal(
            z["original"].argmax(axis=1),
            z["reloaded"].argmax(axis=1),
        )

    print("Training probe recording identities PASS")
    print("Training probe label alignment PASS")
    print("Archived reload predictions PASS")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("root", type=Path)

    parser.add_argument(
        "branch",
        choices=net.BRANCHES,
    )

    parser.add_argument(
        "seed",
        type=int,
        choices=net.SEEDS,
    )

    args = parser.parse_args()

    root = args.root.resolve()

    branch = args.branch
    seed = args.seed

    print("=" * 72)

    print(
        f"FINAL MODEL {branch.upper()} SEED {seed}"
    )

    print("=" * 72)

    print("Environment:", check_environment())

    source = (
        root / "source_commit.txt"
    ).read_text().strip()

    if source != TRAINING_COMMIT:

        raise ValueError(
            "Unexpected training source"
        )

    job = (
        root / "job_id.txt"
    ).read_text().strip()

    if job != "12655519":

        raise ValueError(
            "Unexpected training experiment"
        )

    directory = root / run_name(branch, seed)

    marker = (
        directory / "FINAL_VERIFIED"
    ).read_text().strip()

    if marker != "PASS":

        raise ValueError(
            "Missing final verification marker"
        )

    verify_run(
        root,
        branch,
        seed,
        100,
    )

    check_probe_alignment(
        root,
        branch,
        seed,
    )

    network = load_final_model(
        root,
        branch,
        seed,
    )

    sizes = net.weight_sizes(network)

    print()
    print("Input shape:", network.populations[0].shape)

    print("Output shape:", network.populations[-1].shape)

    print("Checkpoint:", net.CHECKPOINT)

    print()

    for connection in network.connections:

        w = connection.connectivity.weight

        print(
            f"  {connection.name:10s} "
            f"weights={w.size:7d} "
            f"min={w.min():.7f} "
            f"max={w.max():.7f} "
            f"norm={np.linalg.norm(w):.7f}"
        )

    print()

    print("Total weights:", sum(sizes.values()))

    print("Checkpoint SHA256 verification PASS")
    print("Network architecture PASS")
    print("All connection weights restored PASS")
    print("Weight array equality PASS")

    print("GPU compilation: NO")
    print("New training: NO")
    print("Official test accessed: NO")

    print(
        f"FINAL MODEL {branch.upper()} "
        f"SEED {seed} PASS"
    )


if __name__ == "__main__":
    main()
