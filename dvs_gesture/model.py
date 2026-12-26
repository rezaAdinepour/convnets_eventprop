import numpy as np
from ml_genn import InputLayer, Layer, SequentialNetwork
from ml_genn.compilers import EventPropCompiler, InferenceCompiler
from ml_genn.connectivity import AvgPoolConv2D, Conv2D, Dense
from ml_genn.initializers import Normal
from ml_genn.losses import SparseCategoricalCrossentropy
from ml_genn.neurons import LeakyIntegrate, LeakyIntegrateFire, SpikeInput
from ml_genn.optimisers import Adam
from ml_genn.regularisers import SpikeCount
from ml_genn.synapses import Delta, Exponential

from data import BIN_MS, INPUT_SHAPE, NUM_CLASSES

CHANNELS = (16, 16, 8)
HIDDEN_SIZE = 256
TAU_MEM_MS = 50.0
TAU_SYN_MS = 5.0
SPIKING_WEIGHT_SD = 0.9375
SYNAPSES = ("exponential", "delta")

OUTPUT_TAU_MS = 20.0
OUTPUT_WEIGHT_SD = 1.0  # for 256 hidden neurons; scaled so the output drive does not depend on it

INFERENCE_BATCH_SIZE = 32
LAYERS = ("conv1", "conv2", "conv3", "hidden")


def build_network(input_buffer, channels=CHANNELS, hidden_size=HIDDEN_SIZE,
                  tau_mem_ms=TAU_MEM_MS, tau_syn_ms=TAU_SYN_MS, synapse="exponential",
                  subtract_reset=False, spiking_weight_sd=SPIKING_WEIGHT_SD):
    """Three conv layers, a hidden layer and a non-spiking readout.

    input 34x34x2 -> conv1 5x5 stride 2 -> conv2 3x3 -> 2x2 sum pool, conv3 3x3
    -> 2x2 sum pool, hidden -> output (11 leaky integrators, softmax of their weighted mean)
    input_buffer: the most input spikes one batch can hold.
    """
    def lif():
        return LeakyIntegrateFire(v_thresh=1.0, tau_mem=tau_mem_ms, relative_reset=subtract_reset)

    def spiking_synapse():
        return Delta() if synapse == "delta" else Exponential(tau_syn_ms)

    weights = Normal(mean=0.0, sd=spiking_weight_sd)
    c1, c2, c3 = channels
    network = SequentialNetwork()
    with network:
        InputLayer(SpikeInput(max_spikes=input_buffer), INPUT_SHAPE, name="input")
        Layer(Conv2D(weights, c1, 5, conv_strides=2), lif(), synapse=spiking_synapse(),
              record_spikes=True, name="conv1")
        Layer(Conv2D(weights, c2, 3, conv_padding="same"), lif(), synapse=spiking_synapse(),
              record_spikes=True, name="conv2")
        Layer(AvgPoolConv2D(weights, c3, 2, 3, conv_padding="same", sum=True), lif(),
              synapse=spiking_synapse(), record_spikes=True, name="conv3")
        Layer(AvgPoolConv2D(weights, hidden_size, 2, 3, sum=True, flatten=True), lif(),
              hidden_size, synapse=spiking_synapse(), record_spikes=True, name="hidden")
        output_sd = OUTPUT_WEIGHT_SD * (HIDDEN_SIZE / hidden_size) ** 0.5
        Layer(Dense(Normal(mean=0.0, sd=output_sd)),
              LeakyIntegrate(tau_mem=OUTPUT_TAU_MS, readout="avg_var_exp_weight"),
              NUM_CLASSES, synapse=Exponential(tau_syn_ms), name="output")
    return network


def network_from_config(config, input_buffer):
    """The network of a run, from its run_config.json."""
    return build_network(input_buffer, tuple(config["channels"]),
                         config.get("hidden_size", HIDDEN_SIZE), config["tau_mem_ms"],
                         config["tau_syn_ms"], config.get("synapse", "exponential"),
                         config.get("subtract_reset", False), config["spiking_weight_sd"])


def load_weights(network, checkpoints, epoch, layers):
    """Set the input weights of some layers from a checkpoint of another run."""
    for connection in network.connections:
        if connection.name in layers:
            w = np.load(checkpoints / f"{epoch}-{connection.name}-weight.npy")
            connection.connectivity.weight = w.astype(np.float32).ravel()


def compile_for_training(network, example_timesteps, *, learning_rate, batch_size, max_spikes,
                         grad_limit, reg_strength, reg_target, conv_reg_strength=None, seed=1,
                         frozen=(), record_loss=True):
    """EventProp with cross-entropy loss and a spike-count regulariser on every spiking layer.

    reg_strength is (below target, above target); conv_reg_strength, if given, replaces it for
    conv1-3. Frozen layers keep their start weights (lr 0, so they are still checkpointed).
    """
    regularisers = {"all_hidden_populations": SpikeCount(strength=reg_strength,
                                                         target=reg_target)}
    if conv_reg_strength is not None:
        for pop in network.populations:
            if pop.name.startswith("conv"):
                regularisers[pop] = SpikeCount(strength=conv_reg_strength, target=reg_target)
    optimisers = {"all_connections": {"weight": Adam(alpha=learning_rate)}}
    for connection in network.connections:
        if connection.target().name in frozen:
            optimisers[connection] = {"weight": Adam(alpha=0.0)}
    compiler = EventPropCompiler(
        example_timesteps=example_timesteps,
        losses=SparseCategoricalCrossentropy(record_key="loss" if record_loss else None),
        dt=BIN_MS, batch_size=batch_size, max_spikes=max_spikes,
        strict_buffer_checking=True, grad_limit=grad_limit, rng_seed=seed)
    return compiler.compile(network, name="dvs_gesture_train", optimisers=optimisers,
                            regularisers=regularisers)


def compile_for_inference(network, example_timesteps, seed=1):
    compiler = InferenceCompiler(evaluate_timesteps=example_timesteps, dt=BIN_MS,
                                 batch_size=INFERENCE_BATCH_SIZE,
                                 reset_in_syn_between_batches=True, rng_seed=seed)
    return compiler.compile(network, name="dvs_gesture_inference")
