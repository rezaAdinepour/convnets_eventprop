import numpy as np
from ml_genn import Connection, InputLayer, Layer, SequentialNetwork
from ml_genn.compilers import EventPropCompiler, InferenceCompiler
from ml_genn.connectivity import AvgPoolConv2D, Conv2D, Dense
from ml_genn.initializers import Normal, Uniform
from ml_genn.losses import SparseCategoricalCrossentropy
from ml_genn.neurons import LeakyIntegrate, LeakyIntegrateFire, SpikeInput, UserNeuron
from ml_genn.optimisers import Adam
from ml_genn.readouts import AvgVar, AvgVarExpWeight, MaxVar
from ml_genn.regularisers import SpikeCount
from ml_genn.synapses import Delta, Exponential

from data import BIN_MS, INPUT_SHAPE, NUM_CLASSES

TAU_MEM_MS = 20.0
TAU_SYN_MS = 5.0
LEARNING_RATE = 0.001

SPIKING_WEIGHT_SD = 0.375
OUTPUT_WEIGHT_SD = 1.0
HIDDEN_SIZE = 256

BATCH_SIZE = 32
SEED = 1

MAX_SPIKES = 6242
GRAD_LIMIT = 100.0

REG_TARGET = 100.0
REG_STRENGTH = (1e-10, 1e-10)

# delays only work on the dense output for now (GeNN 5.5.0 fails on conv kernels)
LAYER_NAMES = ("output",)
MAX_DELAY_MS = 150.0
INIT_DELAY_MS = 50.0
DELAY_LEARNING_RATE = 0.1

DOWNSAMPLING = ("pool", "stride", "conv3-stride")
SYNAPSES = ("exponential", "delta")
READOUTS = {"avg_var_exp_weight": AvgVarExpWeight, "avg_var": AvgVar, "max_var": MaxVar}

CHANNELS = (16, 16, 8)

ADAPT_TAU_MS = 500.0

# keys of our conv layers in the snnTorch checkpoint of Arfa et al. (same 16/16/8 layout)
ARFA_CONV_KEYS = {"conv1": "0.weight", "conv2": "2.weight", "conv3": "5.weight"}


def build_network(max_input_spikes_per_batch, delay_layers=(),
                  max_delay_ms=MAX_DELAY_MS, init_delay_ms=INIT_DELAY_MS,
                  downsample="pool", hidden=True, tau_mem_ms=TAU_MEM_MS, tau_syn_ms=TAU_SYN_MS,
                  spiking_weight_sd=SPIKING_WEIGHT_SD, channels=CHANNELS,
                  synapse="exponential", subtract_reset=False, readout="avg_var_exp_weight",
                  input_channels=INPUT_SHAPE[2], recurrent_weight_sd=0.0,
                  adapt_beta=0.0, adapt_tau_ms=ADAPT_TAU_MS, hidden_size=HIDDEN_SIZE,
                  readout_start_ms=None, tau_syn_conv_ms=None):
    def lif():
        return LeakyIntegrateFire(v_thresh=1.0, tau_mem=tau_mem_ms,
                                  relative_reset=subtract_reset)

    def hidden_neuron():
        if adapt_beta == 0:
            return lif()
        # adaptive threshold (Bellec et al. 2018): each spike raises it by beta
        if subtract_reset:
            raise ValueError("Adaptation needs the plain reset")
        return UserNeuron(vars={"v": ("(-v + Isyn) / tau_mem", "0.0"),
                                "a": ("-a / tau_adapt", "a + 1.0")},
                          threshold="v - 1.0 - beta * a", output_var_name="v",
                          param_vals={"tau_mem": tau_mem_ms, "tau_adapt": adapt_tau_ms,
                                      "beta": adapt_beta},
                          var_vals={"v": 0.0, "a": 0.0})

    def spiking_synapse(conv=False):
        # tau_syn_conv_ms (if given) is the tau of the synapses into conv1-3 only
        tau = tau_syn_conv_ms if conv and tau_syn_conv_ms is not None else tau_syn_ms
        return Delta() if synapse == "delta" else Exponential(tau)

    def delay(name):
        # must not be constant, otherwise mlGeNN skips the delayed adjoints
        if name not in delay_layers:
            return {}
        return dict(delay=Uniform(0.0, init_delay_ms / BIN_MS))

    def layer_delay(name):
        if name not in delay_layers:
            return {}
        return dict(max_delay_steps=round(max_delay_ms / BIN_MS))

    spiking_weights = Normal(mean=0.0, sd=spiking_weight_sd)
    c1, c2, c3 = channels
    network = SequentialNetwork()
    with network:
        InputLayer(SpikeInput(max_spikes=max_input_spikes_per_batch),
                   INPUT_SHAPE[:2] + (input_channels,), name="input")
        Layer(Conv2D(spiking_weights, c1, 5, conv_strides=2, **delay("conv1")),
              lif(), synapse=spiking_synapse(conv=True), record_spikes=True, name="conv1",
              **layer_delay("conv1"))
        Layer(Conv2D(spiking_weights, c2, 3, conv_padding="same", **delay("conv2")),
              lif(), synapse=spiking_synapse(conv=True), record_spikes=True, name="conv2",
              **layer_delay("conv2"))
        if downsample == "pool":
            conv3 = AvgPoolConv2D(spiking_weights, c3, 2, 3, conv_padding="same", sum=True,
                                  **delay("conv3"))
        else:
            conv3 = Conv2D(spiking_weights, c3, 3, conv_strides=2, **delay("conv3"))
        Layer(conv3, lif(), synapse=spiking_synapse(conv=True), record_spikes=True, name="conv3",
              **layer_delay("conv3"))
        if hidden:
            if downsample != "stride":
                connectivity = AvgPoolConv2D(spiking_weights, hidden_size, 2, 3, sum=True,
                                             flatten=True, **delay("hidden"))
            else:
                connectivity = Dense(spiking_weights, **delay("hidden"))
            hidden_layer = Layer(connectivity, hidden_neuron(), hidden_size,
                                 synapse=spiking_synapse(),
                                 record_spikes=True, name="hidden", **layer_delay("hidden"))
            if recurrent_weight_sd > 0:
                Connection(hidden_layer.population(), hidden_layer.population(),
                           Dense(Normal(mean=0.0, sd=recurrent_weight_sd)),
                           spiking_synapse(), name="recurrent")
        elif recurrent_weight_sd > 0:
            raise ValueError("A recurrent connection needs the hidden layer")
        # the readout can skip the start of the trial (window runs to the trial end)
        output_readout = (readout if readout_start_ms is None
                          else READOUTS[readout](window_start=readout_start_ms))
        # same output drive at the start whatever the hidden size
        output_sd = OUTPUT_WEIGHT_SD * ((HIDDEN_SIZE / hidden_size) ** 0.5 if hidden else 1.0)
        Layer(Dense(Normal(mean=0.0, sd=output_sd), **delay("output")),
              LeakyIntegrate(tau_mem=TAU_MEM_MS, readout=output_readout),
              NUM_CLASSES, synapse=Exponential(tau_syn_ms), name="output",
              **layer_delay("output"))
    return network


def load_arfa_conv(network, scale):
    """Start conv1-3 from the kernels of Arfa et al., times scale."""
    from plots import REFERENCE, load_state_dict
    state = load_state_dict(REFERENCE)
    for connection in network.connections:
        key = ARFA_CONV_KEYS.get(connection.name)
        if key is None:
            continue
        # (out, in, kh, kw) -> (kh, kw, in, out), flattened like our checkpoints
        w = np.transpose(state[key], (2, 3, 1, 0)).astype(np.float32)
        connection.connectivity.weight = (w * scale).ravel()


def load_weights(network, checkpoints, epoch, layers):
    """Start the input weights of some layers from a checkpoint of another run."""
    for connection in network.connections:
        if connection.name not in layers:
            continue
        w = np.load(checkpoints / f"{epoch}-{connection.name}-weight.npy")
        connection.connectivity.weight = w.astype(np.float32).ravel()


def delay_connections(network):
    return [c for c in network.connections if c.max_delay_steps is not None]


def compile_for_training(network, example_timesteps, grad_limit=GRAD_LIMIT,
                         reg_strength=REG_STRENGTH, reg_target=REG_TARGET, seed=SEED,
                         delay_learning_rate=DELAY_LEARNING_RATE,
                         learning_rate=LEARNING_RATE, output_lr_factor=1.0,
                         batch_size=BATCH_SIZE, max_spikes=MAX_SPIKES, tau_pops=(), tau_lr=0.0,
                         conv_reg_target=None, frozen=(), conv_lr_factor=1.0,
                         conv_reg_strength=None):
    regularisers = {"all_hidden_populations": SpikeCount(strength=reg_strength,
                                                         target=reg_target)}
    # conv layers can get their own spike target and strength
    if conv_reg_target is not None or conv_reg_strength is not None:
        target = reg_target if conv_reg_target is None else conv_reg_target
        strength = reg_strength if conv_reg_strength is None else conv_reg_strength
        for pop in network.populations:
            if pop.name.startswith("conv"):
                regularisers[pop] = SpikeCount(strength=strength, target=target)
    compiler = EventPropCompiler(
        example_timesteps=example_timesteps,
        losses=SparseCategoricalCrossentropy(record_key="loss"),
        dt=BIN_MS, batch_size=batch_size, max_spikes=max_spikes,
        strict_buffer_checking=True, grad_limit=grad_limit, rng_seed=seed)
    adam = Adam(alpha=learning_rate)
    optimisers = {"all_connections": {"weight": adam}}
    if output_lr_factor != 1.0:
        output = next(c for c in network.connections if c.target().name == "output")
        optimisers[output] = {"weight": Adam(alpha=learning_rate * output_lr_factor)}
    # the conv layers can learn more slowly than hidden and output
    if conv_lr_factor != 1.0:
        for connection in network.connections:
            if connection.target().name.startswith("conv"):
                optimisers[connection] = {"weight": Adam(alpha=learning_rate * conv_lr_factor)}
    # frozen layers keep their start weights; lr 0 so they are still checkpointed
    for connection in network.connections:
        if connection.target().name in frozen:
            optimisers[connection] = {"weight": Adam(alpha=0.0)}
    for connection in delay_connections(network):
        optimisers.setdefault(connection, {})["delay"] = Adam(alpha=delay_learning_rate)
    # per-neuron tau_mem; lr 0 keeps it fixed but still checkpointed
    for pop in tau_pops:
        optimisers[pop] = {"tau_mem": Adam(alpha=tau_lr)}
    return compiler.compile(network, name="dvs_gesture_train", optimisers=optimisers,
                            regularisers=regularisers)


def compile_for_inference(network, example_timesteps, seed=SEED):
    compiler = InferenceCompiler(evaluate_timesteps=example_timesteps,
                                 dt=BIN_MS, batch_size=BATCH_SIZE,
                                 reset_in_syn_between_batches=True, rng_seed=seed)
    return compiler.compile(network, name="dvs_gesture_inference")
