"""CPU-only architecture and archived checkpoint compatibility checks."""

import argparse
import inspect
import json
import sys

from importlib.metadata import version
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import networks as network_api

from ml_genn.compilers import EventPropCompiler
from ml_genn.initializers import Normal
from ml_genn.neurons import (
    SpikeInput,
    LeakyIntegrateFire,
    LeakyIntegrate,
)
from ml_genn.readouts import AvgVarExpWeight
from ml_genn.synapses import Exponential

from preprocessing import FOLDS
from train import lr_factor

model = network_api.model


EXPECTED_WEIGHTS = {
    "regup": {
        "conv1": 1200,
        "conv2": 5184,
        "conv3": 3456,
        "hidden": 73728,
        "output": 5632,
    },
    "spatial": {
        "conv1": 453888,
        "output": 2816,
    },
    "temporal": {
        "conv1": 340992,
        "output": 2816,
    },
}


EXPECTED_TOTALS = {
    "regup": 89200,
    "spatial": 456704,
    "temporal": 343808,
}


def check_architecture(network, branch):

    populations = network.populations

    if branch == "regup":

        expected = {
            "input": (34, 34, 2),
            "conv1": (15, 15, 24),
            "conv2": (15, 15, 24),
            "conv3": (7, 7, 16),
            "hidden": (512,),
            "output": (11,),
        }

    else:

        expected = {
            "input": network_api.SHAPES[branch],
            "conv1": (256,),
            "output": (11,),
        }

    observed = {
        p.name: tuple(map(int, p.shape))
        for p in populations
    }

    assert observed == expected, (observed, expected)

    assert len(populations) == len(expected)
    assert list(observed) == list(expected)

    assert isinstance(
        populations[0].neuron, SpikeInput
    )

    assert populations[0].neuron.max_spikes == (
        network_api.ARCHIVED_INPUT_BUFFERS[branch]
    )

    for population in populations[1:-1]:

        neuron = population.neuron

        assert isinstance(neuron, LeakyIntegrateFire)

        assert neuron.v_thresh == 1.0
        assert not neuron.relative_reset

        assert neuron.tau_mem == (
            50.0 if branch == "regup" else 20.0
        )

    output = populations[-1].neuron

    assert isinstance(output, LeakyIntegrate)
    assert output.tau_mem == 20.0
    assert isinstance(output.readout, AvgVarExpWeight)

    for connection in network.connections:

        assert isinstance(
            connection.synapse, Exponential
        )

        assert connection.synapse.tau == 5.0

        weight = connection.connectivity.weight

        assert isinstance(weight, Normal)
        assert weight.mean == 0.0

        if branch == "regup":

            expected_sd = (
                np.sqrt(256 / 512)
                if connection.name == "output"
                else 0.9375
            )

        else:

            expected_sd = (
                0.4 if connection.name == "output"
                else 0.45
            )

        np.testing.assert_allclose(
            weight.sd,
            expected_sd,
            rtol=1e-12,
            atol=1e-12,
        )

    sizes = network_api.weight_sizes(network)

    assert sizes == EXPECTED_WEIGHTS[branch], sizes
    assert sum(sizes.values()) == EXPECTED_TOTALS[branch]

    print("\nPopulations")

    for name, shape in observed.items():
        print(f"  {name:12s} {shape}")

    print("\nTrainable weights")

    for name, count in sizes.items():
        print(f"  {name:12s} {count:9d}")

    print("Total weights:", sum(sizes.values()))
    print("Neuron dynamics PASS")
    print("Synapse dynamics PASS")
    print("Initializers PASS")
    print("Readout PASS")
    print("Architecture PASS")


def check_configuration(branch, cfg, seed):

    options = network_api.training_options(
        branch, seed
    )

    assert cfg["epochs"] == network_api.EPOCHS
    assert cfg["seed"] == seed
    assert cfg["batch_size"] == options["batch_size"]
    assert cfg["max_spikes"] == options["max_spikes"]
    assert cfg["grad_limit"] == options["grad_limit"]

    assert cfg["input_buffer"] == (
        network_api.ARCHIVED_INPUT_BUFFERS[branch]
    )

    if branch == "regup":

        expected = network_api.REGUP

        for key in (
            "channels",
            "hidden_size",
            "tau_mem_ms",
            "tau_syn_ms",
            "synapse",
            "spiking_weight_sd",
            "lr",
            "lr_schedule",
            "warmup_epochs",
            "reg_strength",
            "reg_strength_conv",
            "reg_target",
            "aug_shift_px",
            "aug_zoom",
            "aug_rotate_deg",
            "crop_ms",
            "encoding",
        ):

            assert cfg[key] == expected[key], key

        assert not cfg["subtract_reset"]

        assert cfg["example_timesteps"] == (
            options["example_timesteps"]
        )

        assert cfg["lr"] == options["learning_rate"]

        assert tuple(cfg["reg_strength"]) == (
            options["reg_strength"]
        )

        assert tuple(cfg["reg_strength_conv"]) == (
            options["conv_reg_strength"]
        )

    else:

        assert cfg["representation"] == (
            "full" if branch == "spatial" else "mirror"
        )

        assert tuple(cfg["input_shape"]) == (
            network_api.SHAPES[branch]
        )

        assert cfg["timesteps"] == options["example_timesteps"]
        assert cfg["input_window"] == 96
        assert cfg["filters"] == 16
        assert cfg["learning_rate"] == options["learning_rate"]
        assert cfg["tau_mem"] == 20.0
        assert cfg["tau_syn"] == 5.0
        assert cfg["conv_sd"] == 0.45
        assert cfg["output_sd"] == 0.4

        assert options["reg_strength"] == (0.0, 0.0)


def check_weights(network, directory, branch):

    checkpoint = network_api.CHECKPOINT

    folder = directory / "checkpoints"

    layers = tuple(EXPECTED_WEIGHTS[branch])

    expected_arrays = {}

    for name in layers:

        path = folder / f"{checkpoint}-{name}-weight.npy"

        w = np.load(
            path, allow_pickle=False
        )

        assert w.dtype == np.float32, path
        assert np.isfinite(w).all(), path
        assert w.size == EXPECTED_WEIGHTS[branch][name], path

        expected_arrays[name] = w.reshape(-1)

    model.load_weights(
        network,
        folder,
        checkpoint,
        layers
    )

    for connection in network.connections:

        name = connection.name

        np.testing.assert_array_equal(
            connection.connectivity.weight,
            expected_arrays[name]
        )

    return len(layers)


def main():

    if not __debug__:
        raise RuntimeError("Assertions must be enabled")

    parser = argparse.ArgumentParser()

    parser.add_argument("backup", type=Path)

    parser.add_argument(
        "branch",
        choices=network_api.BRANCHES
    )

    args = parser.parse_args()

    branch = args.branch
    root = args.backup.resolve() / "files"

    print("\n" + "=" * 72)
    print("NETWORK:", branch.upper())
    print("=" * 72)

    versions = {
        key: version(key)
        for key in ("ml_genn", "pygenn", "numpy")
    }

    print("Environment:", versions)

    assert model.EventPropCompiler is EventPropCompiler

    network_api.verify_settings()

    network = network_api.build_network(
        branch,
        network_api.ARCHIVED_INPUT_BUFFERS[branch]
    )

    check_architecture(network, branch)

    for seed in network_api.SEEDS:

        options = network_api.training_options(
            branch, seed
        )

        inspect.signature(
            model.compile_for_training
        ).bind(network, **options)

        print(
            f"EventProp arguments seed={seed} PASS"
        )

    if branch == "regup":

        schedule = [
            network_api.LEARNING_RATES[branch]
            * lr_factor(epoch, 100, 5, "cosine")
            for epoch in range(100)
        ]

        np.testing.assert_allclose(
            schedule[:5],
            [0.0024, 0.0048, 0.0072, 0.0096, 0.012]
        )

        np.testing.assert_allclose(
            schedule[-1],
            3.2804559544437062e-06
        )

        print("Learning-rate schedule PASS")

    regup_runs = {}

    if branch == "regup":

        for path in root.glob(
            "dvs_gesture_*_regup_*/run_config.json"
        ):

            cfg = json.loads(path.read_text())

            key = (
                tuple(sorted(cfg["val_subjects"])),
                cfg["seed"]
            )

            assert key not in regup_runs

            regup_runs[key] = path.parent

        assert len(regup_runs) == 16

    checked_weights = 0
    checked_models = 0

    print("\nChecking archived model compatibility")

    for f, (tag, low, high, _, _) in enumerate(FOLDS):

        subjects = tuple(range(low, high + 1))

        for seed in network_api.SEEDS:

            if branch == "regup":

                directory = regup_runs[
                    (subjects, seed)
                ]

                config = directory / "run_config.json"

            elif branch == "spatial":

                directory = (
                    root
                    / "dvs_countcv.L6CsR1p7"
                    / f"full_{tag}_seed{seed}"
                )

                config = directory / "config.json"

            else:

                directory = (
                    root
                    / "dvs_geometry8.12653065"
                    / "center_scale"
                    / "source"
                    / f"mirror_{tag}_seed{seed}"
                )

                config = directory / "config.json"

            cfg = json.loads(config.read_text())

            check_configuration(
                branch, cfg, seed
            )

            if branch != "regup":

                assert cfg["fold"] == f

                assert tuple(
                    cfg["validation_subjects"]
                ) == subjects

            checked_weights += check_weights(
                network,
                directory,
                branch
            )

            checked_models += 1

        print(f"Fold {tag}  seeds 1,2 PASS")

    assert checked_models == 16

    assert checked_weights == (
        80 if branch == "regup" else 32
    )

    print("\nModels verified:", checked_models)
    print("Checkpoint weights verified:", checked_weights)
    print("Checkpoint loading PASS")
    print("EventProp configuration PASS")

    print("GPU compilation: NO")
    print("Training: NO")
    print("Official test data accessed: NO")

    print(f"NETWORK {branch.upper()} PASS")


if __name__ == "__main__":
    main()
