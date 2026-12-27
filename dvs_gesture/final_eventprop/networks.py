"""Selected ConvSNN architectures and EventProp training options."""

import json
import sys

from pathlib import Path

import numpy as np

from ml_genn import (
    SequentialNetwork,
    InputLayer,
    Layer,
)

from ml_genn.connectivity import (
    AvgPoolConv2D,
    Conv2D,
    Dense,
)

from ml_genn.initializers import Normal

from ml_genn.neurons import (
    SpikeInput,
    LeakyIntegrateFire,
    LeakyIntegrate,
)

from ml_genn.synapses import Exponential


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import model

from train import load_config

from features import (
    SPATIAL_SHAPE,
    TEMPORAL_SHAPE,
)


SELECTION = json.loads(
    (HERE / "selection.json").read_text()
)

REGUP = load_config(
    HERE.parent / "configs" / "best.json"
)

BRANCHES = ("regup", "spatial", "temporal")

SEEDS = tuple(
    SELECTION["validation"]["training_seeds"]
)

EPOCHS = SELECTION["validation"]["training_epochs"]

CHECKPOINT = SELECTION["validation"]["checkpoint_index"]

SHAPES = {
    "regup": (34, 34, 2),
    "spatial": SPATIAL_SHAPE,
    "temporal": TEMPORAL_SHAPE,
}

TIMESTEPS = {
    "regup": 3999,
    "spatial": 128,
    "temporal": 128,
}

BATCH_SIZES = {
    branch: SELECTION["branches"][branch]["batch_size"]
    for branch in BRANCHES
}

LEARNING_RATES = {
    branch: SELECTION["branches"][branch]["learning_rate"]
    for branch in BRANCHES
}

MAX_SPIKES = {
    "regup": 8000,
    "spatial": 260,
    "temporal": 260,
}

ARCHIVED_INPUT_BUFFERS = {
    "regup": 21566080,
    "spatial": 165856,
    "temporal": 293344,
}


def verify_settings():

    if SELECTION["learning_rule"] != "EventProp":
        raise ValueError("Unexpected learning rule")

    if SELECTION["method"] != "B_center_scale":
        raise ValueError("Unexpected ensemble")

    if SEEDS != (1, 2):
        raise ValueError("Unexpected training seeds")

    if EPOCHS != 100 or CHECKPOINT != EPOCHS - 1:
        raise ValueError("Unexpected training protocol")

    expected = SELECTION["branches"]["regup"]

    assert REGUP["channels"] == expected["channels"]
    assert REGUP["hidden_size"] == expected["hidden_size"]
    assert REGUP["batch_size"] == expected["batch_size"]
    assert REGUP["lr"] == expected["learning_rate"]
    assert REGUP["epochs"] == EPOCHS
    assert REGUP["max_spikes"] == MAX_SPIKES["regup"]
    assert REGUP["lr_schedule"] == "cosine"
    assert REGUP["warmup_epochs"] == 5
    assert REGUP["reg_strength"] == [5e-9, 5e-9]
    assert REGUP["reg_strength_conv"] == [0, 5e-9]
    assert REGUP["reg_target"] == 100

    for branch in ("spatial", "temporal"):

        config = SELECTION["branches"][branch]

        assert tuple(config["input_shape"]) == SHAPES[branch]
        assert config["timesteps"] == TIMESTEPS[branch]
        assert config["input_window"] == 96
        assert config["filters"] == 16

    assert SELECTION["branches"]["temporal"]["mirror_training"]
    assert not SELECTION["branches"]["temporal"]["mirror_inference"]


def build_network(branch, input_buffer):
    """Construct one network in a fresh Python process."""

    verify_settings()

    if branch not in BRANCHES:
        raise ValueError(f"Unknown branch {branch}")

    if int(input_buffer) <= 0:
        raise ValueError("Invalid input spike buffer")

    input_buffer = int(input_buffer)

    if branch == "regup":
        return model.network_from_config(
            REGUP,
            input_buffer
        )

    config = SELECTION["branches"][branch]

    network = SequentialNetwork()

    with network:

        InputLayer(
            SpikeInput(max_spikes=input_buffer),
            SHAPES[branch],
            record_spikes=True,
            name="input",
        )

        Layer(
            Conv2D(
                Normal(mean=0.0, sd=0.45),
                config["filters"],
                3,
                conv_padding="same",
                flatten=True,
            ),
            LeakyIntegrateFire(
                v_thresh=1.0,
                tau_mem=20.0,
            ),
            synapse=Exponential(5.0),
            record_spikes=True,
            name="conv1",
        )

        Layer(
            Dense(
                Normal(mean=0.0, sd=0.4)
            ),
            LeakyIntegrate(
                tau_mem=20.0,
                readout="avg_var_exp_weight",
            ),
            11,
            synapse=Exponential(5.0),
            name="output",
        )

    return network


def training_options(branch, seed):
    """Return the frozen EventProp compiler parameters."""

    verify_settings()

    if branch not in BRANCHES:
        raise ValueError(f"Unknown branch {branch}")

    if seed not in SEEDS:
        raise ValueError(f"Unexpected seed {seed}")

    regup = branch == "regup"

    return {
        "example_timesteps": TIMESTEPS[branch],
        "learning_rate": LEARNING_RATES[branch],
        "batch_size": BATCH_SIZES[branch],
        "max_spikes": MAX_SPIKES[branch],
        "grad_limit": 200.0,
        "reg_strength": (
            tuple(REGUP["reg_strength"])
            if regup else (0.0, 0.0)
        ),
        "reg_target": (
            REGUP["reg_target"] if regup else 1.0
        ),
        "conv_reg_strength": (
            tuple(REGUP["reg_strength_conv"])
            if regup else None
        ),
        "seed": int(seed),
        "frozen": (),
        "record_loss": regup,
    }


def compile_training(network, branch, seed):
    """Compile genuine EventProp training on a compute node."""

    return model.compile_for_training(
        network,
        **training_options(branch, seed)
    )


def compile_inference(network, branch, seed):

    if branch not in BRANCHES or seed not in SEEDS:
        raise ValueError("Invalid inference configuration")

    return model.compile_for_inference(
        network,
        TIMESTEPS[branch],
        seed=seed,
    )


def weight_sizes(network):
    """Calculate trainable weight counts from connectivity."""

    sizes = {}

    for connection in network.connections:

        link = connection.connectivity

        source = connection.source().shape
        target = connection.target().shape

        if isinstance(link, Dense):

            size = int(
                np.prod(source) * np.prod(target)
            )

        elif isinstance(link, (Conv2D, AvgPoolConv2D)):

            size = int(
                np.prod(link.conv_size)
                * source[-1]
                * link.filters
            )

        else:

            raise TypeError(
                f"Unexpected connectivity {type(link)}"
            )

        if connection.name in sizes:
            raise ValueError("Duplicate connection name")

        sizes[connection.name] = size

    return sizes
