"""Synchronous EventProp for the DVS ConvSNN, using mlGeNN a00d91b.

The stock trainer overlaps forward(b+1) with backward(b). Here each real
batch is followed by a silent forward pass to replay its tape immediately.
The adjoints, ring buffers, gradient reductions and Adam updates are GeNN's.
Only the order of calls and the optional training objectives change.
"""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ml_genn import Connection, Population
from ml_genn.connectivity import Dense
from ml_genn.neurons import LeakyIntegrate
from ml_genn.readouts import AvgVarExpWeight
from ml_genn.synapses import Exponential
from pygenn import VarAccess

from data import NUM_CLASSES
from gradient_check import get_weights, gradient_updates
from model import OUTPUT_TAU_MS

PAD = 255  # outside the class range, fits mlGeNN's uint8_t ExampleLabel


def windows(steps, count):
    # Cover every timestep exactly once, including e.g. the 3999th sample.
    return [(i * steps // count, (i + 1) * steps // count) for i in range(count)]


def probabilities_and_loss(logits, labels):
    z = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(z).all():
        raise FloatingPointError("Non-finite classification scores")
    z = z - z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return np.exp(log_p), -log_p[np.arange(len(labels)), labels]


def class_slopes(logits, probabilities, labels):
    """Derivative of summed CE when each class's incoming weights are rescaled.

    The leaky integrators start at zero, have no bias and receive no feedback.
    Multiplying one column of the dense weights by a scales that logit by a.
    This checks the terminal gradients independently of the spike adjoints.
    """
    residual = probabilities.copy()
    residual[np.arange(len(labels)), labels] -= 1.0
    return np.sum(logits * residual, axis=0)


class TrainingReadout(AvgVarExpWeight):
    """The usual gesture score plus optional CE terms on shorter intervals.

    Window k integrates exp(-(s-start)/width) * v(s) / width. Its loss has
    weight local_weight * active_fraction[k]. During replay the contribution
    to the voltage adjoint is that same kernel times (one_hot - p) / B.
    No LIF state is reset at a window boundary. The global term uses mlGeNN's
    existing drive. Inference uses the original whole-gesture readout alone.
    """
    def __init__(self, count=0, local_weight=0.0, scale=1.0):
        super().__init__()
        self.count = count
        self.local_weight = local_weight
        self.scale = scale

    def add_readout_logic(self, model, **kwargs):
        super().add_readout_logic(model, **kwargs)
        if kwargs["dt"] != 1 or self.count > kwargs["example_timesteps"]:
            raise ValueError("Temporal supervision needs 1 ms steps and nonempty windows")
        for i, (start, stop) in enumerate(windows(kwargs["example_timesteps"], self.count)):
            width = stop - start
            model.add_var(f"LocalScore{i}", "scalar", 0.0)
            # The residual is uploaded after the forward pass and survives Reset.
            model.add_var(f"LocalError{i}", "scalar", 0.0,
                          VarAccess.READ_ONLY_DUPLICATE, reset=False)
            model.append_sim_code(f"""
                if (t >= {start} && t < {stop}) {{
                    LocalScore{i} += exp(-(t - {start}) / {width}.0) *
                                     {self.output_var_name} / {width}.0;
                }}
            """)

    def back_windowed_readout_code(self, code, example_timesteps, dt):
        # EventPropCompiler calls this inside its Trial > 0 block, before
        # integrating Lambdav. Match forward sample s with T - 1 - t.
        terms = [code]
        for i, (start, stop) in enumerate(windows(example_timesteps, self.count)):
            width = stop - start
            terms.append(f"""
                if (t >= {example_timesteps - stop} && t < {example_timesteps - start}) {{
                    drive += LocalError{i} * exp(-({example_timesteps - 1 - start}.0 - t)
                                                 / {width}.0) / (num_batch * {width}.0);
                }}
            """)
        terms.append(f"drive *= {float(self.scale)};")
        return f"if (YTrueBack != {PAD}) {{\n" + "\n".join(terms) + "\n}"

    def upload_local_errors(self, group, steps, lengths, labels):
        # Ignore trailing silent windows of short recordings. Weight a
        # partly observed window by its share of the actual recording.
        n = len(labels)
        loss = np.zeros(n)
        slopes = np.zeros(NUM_CLASSES)
        for i, (start, stop) in enumerate(windows(steps, self.count)):
            share = np.clip(lengths - start, 0, stop - start) / lengths
            scores = group.vars[f"LocalScore{i}"]
            scores.pull_from_device()
            p, ce = probabilities_and_loss(scores.view[:n], labels)
            loss += share * ce
            slopes += class_slopes(share[:, None] * scores.view[:n], p, labels)
            error = group.vars[f"LocalError{i}"]
            error.view.fill(0)
            p[np.arange(n), labels] -= 1.0
            error.view[:n] = -self.local_weight * share[:, None] * p
            error.push_to_device()
        return loss.sum(), self.local_weight * slopes


def prepare_network(network, spiking, output, args):
    """Add training-only classifiers. No auxiliary connection feeds the main prediction."""
    output.neuron.readout = TrainingReadout(args.local_windows, args.local_weight)
    # SpikeCount already exists on these populations for the regulariser.
    # Avoid transferring the complete spike raster just to count events.
    for layer in spiking:
        layer.record_spikes = False
    heads = [output]
    if args.aux_weight:
        with network:
            for source in spiking:
                if source.name not in ("conv2", "conv3"):
                    continue
                name = f"aux_{source.name}"
                readout = TrainingReadout(scale=args.aux_weight / 2)
                head = Population(LeakyIntegrate(tau_mem=OUTPUT_TAU_MS, readout=readout),
                                  NUM_CLASSES, name=name)
                # Start with uniform predictions. These trainable classifiers
                # acquire their own features without random initial feedback.
                Connection(source, head, Dense(0.0), synapse=Exponential(args.tau_syn_ms),
                           name=name)
                heads.append(head)
        if len(heads) != 3:
            raise RuntimeError("Expected conv2 and conv3 for auxiliary supervision")
    return heads


@dataclass
class Scores:
    total: int = 0
    correct: int = 0
    loss: float = 0.0
    local: float = 0.0
    auxiliary: float = 0.0


class SameBatchTrainer:
    """Runs the custom updates of the pinned EventPropCompiler on one GPU."""
    def __init__(self, compiled, input_pop, spiking, heads, args):
        self.net = compiled
        self.input = input_pop
        self.spiking = spiking
        self.heads = heads
        self.args = args
        self.size = compiled.genn_model.batch_size
        self.steps = compiled.example_timesteps
        self.groups = compiled.neuron_populations
        self.step = 0
        self.connections = list(compiled.connection_populations)
        self.classifiers = {c.name: c for c in self.connections if c.target() in heads}
        self.gradients = gradient_updates(compiled, self.connections)
        self.gradient_file = Path("gradients.csv")
        with self.gradient_file.open("x", newline="") as f:
            csv.writer(f).writerow(["epoch", "layer", "mean_gradient_rms", "weight_change_rms",
                                    "class_slope_cosine", "class_slope_norm_ratio"])

    def _reset(self, replay):
        for group in self.groups.values():
            group.set_dynamic_param_value("Trial", int(replay))
        self.net.custom_update("Reset")
        self.net.genn_model.timestep = 0

    def _simulate(self):
        for _ in range(self.steps):
            self.net.step_time()

    def _weights(self):
        return {c.name: get_weights(self.net, c) for c in self.connections}

    def _forward(self, x, y, counts, train):
        self._reset(False)
        self.net.set_input({self.input: x})
        if train:
            padded = np.full(self.size, PAD, dtype=np.uint8)
            padded[:len(y)] = y
            for head in self.heads:
                self.net.ground_truths[head].push_to_device(
                    self.groups[head], padded, head.shape, self.size, self.steps)
        self._simulate()
        for layer in self.spiking:
            spikes = self.groups[layer].vars["SpikeCount"]
            spikes.pull_from_device()
            if np.any(spikes.view[len(y):]):
                raise RuntimeError(f"Active padding in {layer.name}")
            counts[layer].append(spikes.view[:len(y)].copy())
        return self.net.get_readout(self.heads[0])[:len(y)].copy()

    def _learn(self, y, lengths, scores, logits, probabilities, grad_rms, check):
        n = len(y)
        for name in ("BatchSoftmax1", "BatchSoftmax2", "BatchSoftmax3", "SpikeCountReduce"):
            self.net.custom_update(name)
        main = self.heads[0]
        local_ce, local_slopes = main.neuron.readout.upload_local_errors(
            self.groups[main], self.steps, lengths, y)
        scores.local += local_ce
        expected = {main: class_slopes(logits, probabilities, y) + local_slopes}
        for head in self.heads[1:]:
            z = self.net.get_readout(head)[:n]
            p, ce = probabilities_and_loss(z, y)
            expected[head] = head.neuron.readout.scale * class_slopes(z, p, y)
            scores.auxiliary += ce.sum() / (len(self.heads) - 1)

        # Fixed denominator B for every example. Padded lanes have no
        # classification drive and contribute zero spike deviation. The
        # reduction now represents sum_live(spikes - target) after mlGeNN
        # subtracts B * target. Never duplicate a recording to fill a batch.
        if n < self.size:
            for layer in self.spiking:
                count = self.groups[layer].vars["SpikeCountBackBatch"]
                count.pull_from_device()
                count.view[:] += (self.size - n) * int(self.args.reg_target)
                count.push_to_device()

        self.net.custom_update("ZeroGradient")
        self._reset(True)  # rotates the spike tape and copies YTrue to YTrueBack
        # SpikeInput only reads a spike if StartSpike != EndSpike. Empty
        # all lanes without uploading the large spike-time array again.
        for name in ("StartSpike", "EndSpike"):
            var = self.groups[self.input].vars[name]
            var.view.fill(0)
            var.push_to_device()
        if check:
            for head in self.heads:
                labels = self.groups[head].vars["YTrueBack"]
                labels.pull_from_device()
                actual = labels.view.ravel()
                if not np.array_equal(actual[:n], y) or np.any(actual[n:] != PAD):
                    raise RuntimeError(f"Replay labels differ in {head.name}")
            softmax = self.groups[main].vars["Softmax"]
            softmax.pull_from_device()
            np.testing.assert_allclose(softmax.view[:n], probabilities, rtol=1e-4, atol=1e-6)
        self._simulate()
        if check:
            for layer in self.spiking:
                count = self.groups[layer].vars["SpikeCount"]
                count.pull_from_device()
                if np.any(count.view):
                    raise RuntimeError(f"Replay produced forward spikes in {layer.name}")

        self.net.custom_update("GradientBatchReduce")
        for name, update in self.gradients.items():
            var = update.vars["ReducedGradient"]
            var.pull_from_device()
            rms = np.sqrt(np.mean(np.square(var.view, dtype=np.float64)))
            if not np.isfinite(rms):
                raise FloatingPointError(f"Non-finite gradient in {name} at update {self.step}")
            grad_rms[name] += rms
            if name in self.classifiers:
                conn = self.classifiers[name]
                weights = get_weights(self.net, conn).reshape(-1, NUM_CLASSES)
                # Dense connections are source-major. Inspect the reduced
                # gradients before Adam changes the weights of this batch.
                actual = (weights * var.view.reshape(weights.shape)).sum(axis=0)
                self.slopes[name].append((expected[conn.target()] / self.size, actual))
        for (opt, update), state in zip(self.net.optimisers, self.net.optimiser_state):
            opt.set_step(state, update, self.step)
        self.net.custom_update("GradientLearn")
        self.step += 1
        self.net.custom_update("AbsSumReduceBatch")
        self.net.custom_update("ReduceAssign")

    def _pass(self, x, y, lengths=None):
        train = lengths is not None
        if len(x) != len(y) or len(y) == 0 or np.any((y < 0) | (y >= NUM_CLASSES)):
            raise ValueError("Expected one valid class label per recording")
        if train and (len(lengths) != len(y) or np.any(lengths < 1) or np.any(lengths > self.steps)):
            raise ValueError("Recording lengths inconsistent with the simulation")
        scores = Scores()
        counts = {layer: [] for layer in self.spiking}
        rms = dict.fromkeys(self.gradients, 0.0)
        logits = []
        order = np.random.permutation(len(y)) if train else np.arange(len(y))
        # Spread spare lanes across the epoch instead of a tiny final update.
        batches = np.array_split(order, (len(y) + self.size - 1) // self.size)
        for i, idx in enumerate(batches):
            labels = y[idx]
            z = self._forward([x[j] for j in idx], labels, counts, train)
            probabilities, ce = probabilities_and_loss(z, labels)
            scores.total += len(labels)
            scores.correct += int(np.sum(z.argmax(axis=1) == labels))
            scores.loss += ce.sum()
            if train:
                self._learn(labels, lengths[idx], scores, z, probabilities, rms,
                            check=i in (0, len(batches) - 1) or len(idx) < self.size)
            else:
                logits.append(z)
        split = "train" if train else "validation"
        data = {(split, p.name): np.concatenate(v) for p, v in counts.items()}
        return scores, data, rms if train else np.concatenate(logits)

    def epoch(self, epoch, lr, x, y, lengths, val_x, val_y):
        for state in self.net.optimiser_state:
            state.alpha = lr
        before = self._weights()
        self.slopes = {name: [] for name in self.classifiers}
        first_step = self.step
        train, train_data, rms = self._pass(x, y, lengths)
        updates = self.step - first_step
        if train.total != len(y) or updates != (len(y) + self.size - 1) // self.size:
            raise RuntimeError("Incomplete EventProp epoch")
        after = self._weights()
        with self.gradient_file.open("a", newline="") as f:
            for name, weights in after.items():
                delta = np.sqrt(np.mean((weights - before[name]) ** 2))
                if not np.isfinite(delta) or (epoch == 0 and delta == 0):
                    raise FloatingPointError(f"Invalid weight change in {name} at epoch {epoch}")
                cosine, ratio = None, None
                if name in self.slopes:
                    ref, actual = np.stack(self.slopes[name], axis=1).reshape(2, -1)
                    ref_norm, actual_norm = np.linalg.norm(ref), np.linalg.norm(actual)
                    if ref_norm > 0 and actual_norm > 0:
                        cosine = (actual @ ref) / (ref_norm * actual_norm)
                        ratio = actual_norm / ref_norm
                csv.writer(f).writerow([epoch, name, rms[name] / updates, delta, cosine, ratio])
        print(f"Replay OK: {train.total} training examples, {updates} updates, "
              f"Adam steps {first_step}..{self.step - 1}")
        extra = dict(updates=updates, local_ce=train.local / train.total,
                     auxiliary_ce=train.auxiliary / train.total,
                     objective=(train.loss + self.args.local_weight * train.local
                                + self.args.aux_weight * train.auxiliary) / train.total)
        val, val_data = None, None
        if len(val_y):
            val, val_data, predictions = self._pass(val_x, val_y)
            if any(not np.array_equal(w, after[name]) for name, w in self._weights().items()):
                raise RuntimeError("Validation changed the weights")
            extra["val_loss"] = val.loss / val.total
            if epoch == self.args.epochs - 1:
                np.savez("validation_last.npz", logits=predictions, labels=val_y, epoch=epoch)
        return train, train_data, val, val_data, extra
