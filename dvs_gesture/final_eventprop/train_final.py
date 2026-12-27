"""Training and CPU preflight for the frozen EventProp ensemble."""

import argparse
import contextlib
import hashlib
import json
import os
import sys
import tempfile

from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import networks as net_api

from ml_genn.callbacks import Callback
from ml_genn.serialisers import Numpy
from ml_genn.utils.data import (
    PreprocessedSpikes,
    calc_max_spikes,
)

from preprocessing import training_folds
from training_reference import TemporalReference

from features import (
    ENCODING_SEED,
    MIRROR_LABELS,
    encode,
    extract_features,
    input_layout,
    mirror_temporal,
)

from data import (
    augment_spikes,
    augmentation_growth,
    max_spikes_per_neuron,
)

from train import lr_callback, lr_factor

from mirror_worker import cross_entropy


EXPECTED_HASHES = {
    "raw": (
        "a7220d0a2290917b6d2909bfefb9eb924"
        "16600984e26c1209a03c2822aa2ae6b"
    ),
    "spatial": (
        "74a25750e11b88eb40018b2f6d9bb62c"
        "c948e9bad6a974aa9a989456350028f3"
    ),
    "temporal": (
        "dd20cd778c57237408da732f6ff313da"
        "0574bda8b28436170c01b81eb9eeb981"
    ),
    "mirrored": (
        "8be68537f883588b113d6cc093e318ab"
        "8fed52ed1b3f575474b34ed22a07b983"
    ),
}

EXPECTED_SAMPLES = {
    "regup": 1077,
    "spatial": 1077,
    "temporal": 2154,
}

EXPECTED_SPIKES = {
    "regup": 68566143,
    "spatial": 2598714,
    "temporal": 15153818,
}

EXPECTED_WEIGHTS = {
    "regup": 89200,
    "spatial": 456704,
    "temporal": 343808,
}


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72, flush=True)


def check_hash(key, digest):

    actual = digest.hexdigest()
    expected = EXPECTED_HASHES[key]

    if actual != expected:
        raise ValueError(
            f"{key} SHA256 mismatch\n"
            f"Expected: {expected}\n"
            f"Observed: {actual}"
        )

    print(f"{key} SHA256 PASS")


def read_training_inputs(branch, data, cache, location):

    section("VERIFYING OFFICIAL TRAINING RECORDINGS")

    labels = []
    paths = []
    subjects = []
    raw_spikes = []
    feature_blocks = []

    raw_hash = hashlib.sha256()

    reference = None
    reference_report = None

    archive = os.environ.get("DVS_TEMPORAL_ARCHIVE")

    if branch == "temporal" and archive:
        reference = TemporalReference(archive)

    for fold, batch in enumerate(
        training_folds(data, cache, location)
    ):

        labels.append(
            np.asarray(batch.labels, dtype=np.int64)
        )

        paths.append(batch.paths)
        subjects.append(batch.subjects)

        for name, spike, length in zip(
            batch.paths,
            batch.spikes,
            batch.lengths,
            strict=True,
        ):

            raw_hash.update(
                str(name).encode() + b"\0"
            )

            raw_hash.update(
                np.asarray([length], dtype="<i8").tobytes()
            )

            raw_hash.update(
                np.asarray(
                    spike.end_spikes, dtype="<i8"
                ).tobytes()
            )

            raw_hash.update(
                np.asarray(
                    spike.spike_times, dtype="<f8"
                ).tobytes()
            )

        if branch == "regup":

            raw_spikes.extend(batch.spikes)

        else:

            spatial, temporal = extract_features(
                batch.spikes,
                batch.lengths,
            )

            if reference is not None:
                temporal = reference.select(
                    fold, batch, temporal
                )

            feature_blocks.append(
                spatial if branch == "spatial" else temporal
            )

        print(
            f"Fold {batch.name} "
            f"N={len(batch.labels)} PASS",
            flush=True,
        )

    check_hash("raw", raw_hash)

    if reference is not None:
        reference_report = reference.finish()

    y = np.concatenate(labels)
    paths = np.concatenate(paths)
    subjects = np.concatenate(subjects)

    if len(y) != 1077 or len(np.unique(paths)) != 1077:
        raise ValueError("Incomplete training recordings")

    if set(subjects) != set(range(1, 24)):
        raise ValueError("Unexpected training subjects")

    if set(y) != set(range(11)):
        raise ValueError("Unexpected gesture classes")

    if branch == "regup":

        x = raw_spikes

    else:

        q = np.concatenate(feature_blocks, axis=0)

        check_hash(
            branch,
            hashlib.sha256(q.tobytes(order="C")),
        )

        if branch == "temporal":

            mirrored = mirror_temporal(q)

            check_hash(
                "mirrored",
                hashlib.sha256(
                    mirrored.tobytes(order="C")
                ),
            )

            np.testing.assert_array_equal(
                mirror_temporal(mirrored), q
            )

            np.testing.assert_array_equal(
                MIRROR_LABELS[MIRROR_LABELS],
                np.arange(11),
            )

            q = np.concatenate(
                (q, mirrored), axis=0
            )

            y = np.concatenate(
                (y, MIRROR_LABELS[y])
            )

            np.testing.assert_array_equal(
                y[1077:],
                MIRROR_LABELS[y[:1077]],
            )

            print("Mirror input and label mapping PASS")

        if ENCODING_SEED != 1:
            raise ValueError("Unexpected encoding seed")

        slots, shape, phase = input_layout(branch)

        if tuple(shape) != net_api.SHAPES[branch]:
            raise ValueError("Input shape mismatch")

        size = int(np.prod(shape))

        section("ENCODING TRAINING SPIKES")

        x = []

        for row in q:

            end, times = encode(
                row, slots, size, phase
            )

            x.append(
                PreprocessedSpikes(end, times)
            )

    if len(x) != len(y):
        raise ValueError("Spike and label count mismatch")

    if len(x) != EXPECTED_SAMPLES[branch]:
        raise ValueError("Unexpected training size")

    total = sum(
        len(item.spike_times) for item in x
    )

    if total != EXPECTED_SPIKES[branch]:
        raise ValueError(
            f"Unexpected spike total {total}"
        )

    print("Unique recordings:", len(paths))
    print("Training subjects:", len(np.unique(subjects)))
    print("Training samples:", len(y))
    print("Total spikes:", total)
    print("Class counts:", np.bincount(y).tolist())
    print("Training-only data PASS")

    return x, y, paths, reference_report


def verify_buffers(branch, x):

    section("VERIFYING EVENTPROP SPIKE BUFFERS")

    batch = net_api.BATCH_SIZES[branch]

    growth = 1

    if branch == "regup":

        growth = augmentation_growth(
            net_api.REGUP["aug_zoom"],
            net_api.REGUP["aug_rotate_deg"],
        )

    peak = int(calc_max_spikes(x))
    peak_neuron = int(max_spikes_per_neuron(x))

    buffer = max(
        batch * growth,
        net_api.model.INFERENCE_BATCH_SIZE,
    ) * peak

    expected = net_api.ARCHIVED_INPUT_BUFFERS[branch]

    print("Maximum recording spikes:", peak)
    print("Maximum per-neuron spikes:", peak_neuron)
    print("Augmentation growth bound:", growth)
    print("Calculated input buffer:", buffer)
    print("Archived input buffer:", expected)

    if buffer != expected:
        raise ValueError("Input buffer differs from archive")

    if 2 * peak_neuron + 2 > net_api.MAX_SPIKES[branch]:
        raise ValueError("Insufficient EventProp ring buffer")

    print("Input buffer PASS")
    print("EventProp ring buffer PASS")

    return buffer


def learning_rate(branch, epoch):

    rate = net_api.LEARNING_RATES[branch]

    if branch == "regup":

        rate *= lr_factor(
            epoch,
            net_api.EPOCHS,
            net_api.REGUP["warmup_epochs"],
            net_api.REGUP["lr_schedule"],
        )

    return float(rate)


def epoch_data(branch, seed, epoch, x, y, rng, buffer):

    if branch == "regup":

        cfg = net_api.REGUP

        samples = augment_spikes(
            x,
            rng,
            cfg["aug_shift_px"],
            cfg["aug_zoom"],
            cfg["aug_rotate_deg"],
        )

        order = np.random.permutation(len(y))

    else:

        samples = x

        order = np.random.default_rng(
            seed + 1000 + epoch
        ).permutation(len(y))

    np.testing.assert_array_equal(
        np.sort(order),
        np.arange(len(y)),
    )

    required = (
        net_api.BATCH_SIZES[branch]
        * calc_max_spikes(samples)
    )

    if required > buffer:
        raise ValueError("Augmented input buffer overflow")

    return (
        [samples[i] for i in order],
        y[order],
    )


class Readouts(Callback):

    def __init__(self, output):
        self.output = output

    def create_state(self, compiled_network, **kwargs):
        return compiled_network, []

    def on_batch_end(self, state, batch, metrics):

        compiled, values = state

        values.append(
            compiled.get_readout(self.output).copy()
        )

    def get_data(self, state):

        return (
            "logits",
            np.concatenate(state[1], axis=0),
        )


def checkpoint_weights(directory, index, sizes):

    values = {}

    for layer, expected in sizes.items():

        path = directory / f"{index}-{layer}-weight.npy"

        weight = np.load(
            path, allow_pickle=False
        ).ravel()

        if weight.size != expected:
            raise ValueError(
                f"Invalid checkpoint shape: {layer}"
            )

        if not np.isfinite(weight).all():
            raise FloatingPointError(
                f"Non-finite weights: {layer}"
            )

        values[layer] = weight.copy()

    return values


def verify_logits(logits, count):

    if logits.shape != (count, 11):
        raise ValueError(
            f"Unexpected logits shape {logits.shape}"
        )

    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite logits")


def cpu_preflight(branch, x, y, buffer, network):

    from check_networks import check_architecture

    section("CHECKING NETWORK AND TRAINING INPUTS")

    check_architecture(network, branch)

    sizes = net_api.weight_sizes(network)

    if sum(sizes.values()) != EXPECTED_WEIGHTS[branch]:
        raise ValueError("Trainable weight count mismatch")

    batch_size = net_api.BATCH_SIZES[branch]

    batches = (len(y) + batch_size - 1) // batch_size

    print("Weight sizes:", sizes)
    print("Training samples:", len(y))
    print("Batch size:", batch_size)
    print("Batches per epoch:", batches)

    for seed in net_api.SEEDS:

        np.random.seed(seed)

        rng = np.random.default_rng(seed)

        options = net_api.training_options(branch, seed)

        if options["seed"] != seed:
            raise ValueError("Training seed mismatch")

        for epoch in range(2):

            ex, ey = epoch_data(
                branch, seed, epoch,
                x, y, rng, buffer,
            )

            if len(ex) != len(y):
                raise ValueError("Missing training samples")

            np.testing.assert_array_equal(
                np.bincount(ey, minlength=11),
                np.bincount(y, minlength=11),
            )

            print(
                f"Seed={seed} "
                f"Epoch={epoch + 1} "
                f"N={len(ey)} "
                f"LR={learning_rate(branch, epoch):.8f} "
                f"PASS",
                flush=True,
            )

            del ex, ey

    print("Training permutations PASS")
    print("Training input alignment PASS")
    print("Learning-rate configuration PASS")
    print("GPU compilation: NO")
    print("New training: NO")
    print("Official test accessed: NO")
    print(f"TRAINING PREFLIGHT {branch.upper()} PASS")


def train_model(
    branch,
    seed,
    epochs,
    x,
    y,
    paths,
    buffer,
    network,
    destination,
    versions,
):

    section("STARTING EVENTPROP TRAINING")

    sizes = net_api.weight_sizes(network)

    inp = network.populations[0]
    output = network.populations[-1]

    checkpoints = destination / "checkpoints"

    serialiser = Numpy(str(checkpoints))

    probe_indices = np.linspace(
        0, len(paths) - 1, 32, dtype=np.int64
    )

    probe_x = [x[i] for i in probe_indices]
    probe_y = y[probe_indices]

    config = {
        "branch": branch,
        "seed": seed,
        "epochs": epochs,
        "schedule_epochs": net_api.EPOCHS,
        "training_recordings": len(paths),
        "training_samples": len(y),
        "training_subjects": list(range(1, 24)),
        "input_buffer": buffer,
        "encoding_seed": ENCODING_SEED,
        "eventprop": net_api.training_options(branch, seed),
        "weight_sizes": sizes,
        "versions": versions,
        "source_commit": os.environ.get("DVS_SOURCE_COMMIT"),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "selection_sha256": hashlib.sha256(
            (HERE / "selection.json").read_bytes()
        ).hexdigest(),
        "training_source_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "official_test_used": False,
        "probe_source": "training_only",
    }

    with (destination / "config.json").open("x") as f:
        json.dump(config, f, indent=2, allow_nan=False)

    source_index = (
        np.arange(len(y), dtype=np.int64) % len(paths)
    )

    mirrored = np.arange(len(y)) >= len(paths)

    sample_paths = paths[source_index]

    if len(sample_paths) != len(y):
        raise ValueError("Training manifest alignment failed")

    if branch == "temporal":

        np.testing.assert_array_equal(
            sample_paths[:1077],
            sample_paths[1077:],
        )

        np.testing.assert_array_equal(
            y[1077:],
            MIRROR_LABELS[y[:1077]],
        )

        assert int(mirrored.sum()) == 1077

    elif mirrored.any():

        raise ValueError("Unexpected mirrored samples")

    np.savez(
        destination / "training_manifest.npz",
        paths=sample_paths,
        original_paths=paths,
        labels=y,
        source_index=source_index,
        mirrored=mirrored,
        probe_indices=probe_indices,
    )

    callbacks = []

    if branch == "regup":

        callbacks.append(
            lr_callback(
                net_api.EPOCHS,
                net_api.REGUP["warmup_epochs"],
                net_api.REGUP["lr_schedule"],
            )
        )

    rng = np.random.default_rng(seed)

    compiled = net_api.compile_training(
        network, branch, seed
    )

    metrics_file = destination / "metrics.jsonl"

    with compiled, metrics_file.open("x") as log:

        compiled.save(("initial",), serialiser)

        initial = checkpoint_weights(
            checkpoints, "initial", sizes
        )

        print("Initial weights saved", flush=True)

        for epoch in range(epochs):

            start = perf_counter()

            ex, ey = epoch_data(
                branch, seed, epoch,
                x, y, rng, buffer,
            )

            tm, pm, td, pd = compiled.train_validate(
                {inp: ex},
                {output: ey},
                validation_x={inp: probe_x},
                validation_y={output: probe_y},
                num_epochs=1,
                start_epoch=epoch,
                shuffle=False,
                callbacks=[
                    Readouts(output),
                    *callbacks,
                ],
                validation_callbacks=[
                    Readouts(output)
                ],
            )

            logits = td["logits"][:len(ey)]

            verify_logits(logits, len(ey))

            probe_logits = pd["logits"][:len(probe_y)]

            verify_logits(probe_logits, len(probe_y))

            correct = int(
                (logits.argmax(axis=1) == ey).sum()
            )

            if int(tm[output].correct) != correct:
                raise ValueError("Training metric mismatch")

            if int(tm[output].total) != len(ey):
                raise ValueError("Incomplete training epoch")

            if int(pm[output].total) != len(probe_y):
                raise ValueError("Incomplete reload probe")

            ce = cross_entropy(logits, ey)

            if not np.isfinite(ce):
                raise FloatingPointError(
                    "Non-finite training cross-entropy"
                )

            lr = learning_rate(branch, epoch)

            if not compiled.optimiser_state:
                raise ValueError("No optimizer state")

            for state in compiled.optimiser_state:
                np.testing.assert_allclose(
                    state.alpha,
                    lr,
                    rtol=1e-6,
                    atol=1e-12,
                )

            save_now = (
                epoch < 2
                or (epoch + 1) % 10 == 0
                or epoch == epochs - 1
            )

            if save_now:

                compiled.save((epoch,), serialiser)

                checkpoint_weights(
                    checkpoints, epoch, sizes
                )

            row = {
                "epoch": epoch,
                "train_correct": correct,
                "train_total": len(ey),
                "train_accuracy": correct / len(ey),
                "forward_cross_entropy": ce,
                "learning_rate": lr,
                "seconds": perf_counter() - start,
                "checkpoint_saved": save_now,
            }

            log.write(
                json.dumps(row, allow_nan=False) + "\n"
            )

            log.flush()

            print(
                f"Epoch {epoch + 1:3d}/{epochs} "
                f"Train={100 * correct / len(ey):7.3f}% "
                f"CE={ce:.6f} "
                f"LR={lr:.8f} "
                f"Time={row['seconds']:.2f}s",
                flush=True,
            )

            del ex, ey

    section("VERIFYING EVENTPROP WEIGHT UPDATES")

    final_epoch = epochs - 1

    final = checkpoint_weights(
        checkpoints, final_epoch, sizes
    )

    changes = {}

    for layer in sizes:

        before = initial[layer].astype(np.float64)
        after = final[layer].astype(np.float64)

        change = float(
            np.linalg.norm(after - before)
            / max(np.linalg.norm(before), 1e-12)
        )

        if not np.isfinite(change) or change <= 0:
            raise ValueError(
                f"No valid weight update: {layer}"
            )

        changes[layer] = change

        print(
            f"{layer:12s} relative change={change:.9f} PASS"
        )

    section("RELOADING FINAL CHECKPOINT")

    net_api.model.load_weights(
        network,
        checkpoints,
        final_epoch,
        tuple(sizes),
    )

    inference = net_api.compile_inference(
        network, branch, seed
    )

    with inference:

        result, _ = inference.predict(
            {inp: probe_x},
            output,
            callbacks=[],
        )

        reloaded = result[output].copy()

    verify_logits(reloaded, len(probe_y))

    changed = int(
        (
            probe_logits.argmax(axis=1)
            != reloaded.argmax(axis=1)
        ).sum()
    )

    delta = float(
        np.max(np.abs(probe_logits - reloaded))
    )

    np.savez(
        destination / "reload.npz",
        paths=paths[probe_indices],
        labels=probe_y,
        original=probe_logits,
        reloaded=reloaded,
    )

    report = {
        "branch": branch,
        "seed": seed,
        "checkpoint": final_epoch,
        "probe_recordings": len(probe_y),
        "changed_predictions": changed,
        "max_logit_difference": delta,
        "weight_changes": changes,
        "passed": changed == 0,
    }

    with (destination / "reload.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)

    print(json.dumps(report, indent=2))

    if changed:
        raise RuntimeError(
            "Checkpoint reload prediction mismatch"
        )

    with (destination / "COMPLETE").open("x") as f:
        f.write("PASS\n")

    print("All trainable layers updated PASS")
    print("Final checkpoint reload PASS")
    print("Official test accessed: NO")
    print("EVENTPROP TRAINING PASS")


def main():

    if not __debug__:
        raise RuntimeError("Python assertions must be enabled")

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "branch", choices=net_api.BRANCHES
    )

    parser.add_argument(
        "--data", type=Path, required=True
    )

    parser.add_argument(
        "--cache", type=Path, required=True
    )

    parser.add_argument(
        "--location",
        choices=("local", "artemis"),
        required=True,
    )

    parser.add_argument(
        "--mode",
        choices=("check", "smoke", "full"),
        default="check",
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=net_api.SEEDS,
        default=1,
    )

    parser.add_argument("--output", type=Path)

    args = parser.parse_args()

    if args.mode != "check":

        if args.location != "artemis":
            parser.error("Training requires Artemis")

        if not os.environ.get("SLURM_JOB_ID"):
            parser.error("Training requires a Slurm allocation")

        if args.output is None:
            parser.error("Training requires --output")

        if args.output.exists():
            raise FileExistsError(args.output)

    versions = {
        name: version(name)
        for name in ("ml_genn", "pygenn", "numpy")
    }

    section(f"EVENTPROP {args.branch.upper()}")

    print("Environment:", versions)
    print("Mode:", args.mode)
    print("Location:", args.location)
    print("Training seed:", args.seed)
    print("Encoding seed:", ENCODING_SEED)

    if versions != {
        "ml_genn": "3.0.0",
        "pygenn": "5.5.0",
        "numpy": "2.5.5",
    }:
        raise RuntimeError("Unexpected package versions")

    net_api.verify_settings()

    np.random.seed(args.seed)

    x, y, paths, reference_report = read_training_inputs(
        args.branch,
        args.data,
        args.cache,
        args.location,
    )

    buffer = verify_buffers(args.branch, x)

    network = net_api.build_network(
        args.branch, buffer
    )

    if args.mode == "check":

        cpu_preflight(
            args.branch, x, y, buffer, network
        )

        return

    destination = args.output.resolve()
    destination.mkdir(exist_ok=False)

    if reference_report is not None:

        with (destination / "temporal_reference.json").open("x") as f:
            json.dump(
                reference_report,
                f,
                indent=2,
                allow_nan=False,
            )

    epochs = 2 if args.mode == "smoke" else net_api.EPOCHS

    with tempfile.TemporaryDirectory(
        prefix="dvs_final_",
        dir="/tmp",
    ) as work:

        print("Node-local compilation directory:", work)

        with contextlib.chdir(work):

            train_model(
                args.branch,
                args.seed,
                epochs,
                x,
                y,
                paths,
                buffer,
                network,
                destination,
                versions,
            )


if __name__ == "__main__":
    main()
