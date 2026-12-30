"""Verify final EventProp inference using training recordings only."""

import argparse
import hashlib
import io
import os
import sys

from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import networks as net
import features as ft

from final_models import (
    TRAINING_COMMIT,
    check_environment,
    verify_model_weights,
)

from full_runs import verify_run, run_name

from infer_final import (
    MODELS,
    ORIGINAL,
    predict_model,
    combine_models,
    write_readout,
    read_readout,
    expected_offsets,
)

from inference_inputs import (
    prepare_inputs,
    inference_views,
    inference_buffer,
    validate_raw_inputs,
)

from check_inference_inputs import check_batch_padding
from preprocessing import training_folds
from training_reference import TemporalReference, verify_rounding
from train_final import check_hash

from ml_genn.utils.data import PreprocessedSpikes


EXTRA = "user11_fluorescent/0.npy"

REFERENCE_ROWS = np.array(
    [*range(31), 32], dtype=np.int64
)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def section(title):

    print()
    print("=" * 76)
    print(title)
    print("=" * 76, flush=True)


def verify_training(root):

    section("VERIFYING FINAL TRAINING REFERENCES")

    require(
        (root / "source_commit.txt").read_text().strip()
        == TRAINING_COMMIT,
        "Unexpected training commit",
    )

    require(
        (root / "job_id.txt").read_text().strip()
        == "12655519",
        "Unexpected training job",
    )

    paths = None
    labels = None
    original_paths = None

    references = {}

    for branch, seed in MODELS:

        directory = verify_model_weights(
            root, branch, seed
        )

        require(
            (directory / "FINAL_VERIFIED").read_text().strip()
            == "PASS",
            "Missing final verification marker",
        )

        verify_run(root, branch, seed, 100)

        with np.load(
            directory / "training_manifest.npz",
            allow_pickle=False,
        ) as manifest:

            current_paths = manifest["original_paths"]

            index = manifest["probe_indices"]

            require(
                current_paths.shape == (1077,),
                "Invalid training manifest",
            )

            np.testing.assert_array_equal(
                index,
                np.linspace(0, 1076, 32, dtype=np.int64),
            )

            if original_paths is None:
                original_paths = current_paths.copy()

            np.testing.assert_array_equal(
                current_paths, original_paths
            )

            expected_paths = current_paths[index].copy()
            expected_labels = manifest["labels"][index].copy()

        with np.load(
            directory / "reload.npz",
            allow_pickle=False,
        ) as saved:

            names = saved["paths"]
            y = saved["labels"]
            logits = saved["reloaded"]

            np.testing.assert_array_equal(
                names, expected_paths
            )

            np.testing.assert_array_equal(
                y, expected_labels
            )

            if paths is None:
                paths = names.copy()
                labels = y.copy()

            np.testing.assert_array_equal(names, paths)
            np.testing.assert_array_equal(y, labels)

            require(
                logits.shape == (32, 11)
                and np.isfinite(logits).all(),
                "Invalid reference logits",
            )

            references[(branch, seed)] = (
                logits.astype(np.float64).copy()
            )

    names = tuple(map(str, paths))

    require(
        len(names) == 32 and len(set(names)) == 32,
        "Invalid probe identities",
    )

    require(EXTRA not in names, "Duplicate extra recording")

    # Keep one reference recording in the final partial batch.
    selected = names[:-1] + (EXTRA, names[-1])

    require(len(selected) == 33, "Invalid probe size")

    require(
        tuple(selected[i] for i in REFERENCE_ROWS) == names,
        "Incorrect reference ordering",
    )

    print("Final models:", len(references))
    print("Reference recordings:", len(names))
    print("Reference predictions:", len(names) * len(references))
    print("Extra recording:", EXTRA)
    print("Training reference alignment PASS")

    return selected, labels, references, original_paths


def collect_inputs(data, cache, location, names, labels, original_paths):

    section("COLLECTING TRAINING-ONLY SPIKES")

    wanted = set(names)
    selected = {}
    all_paths = []

    raw = hashlib.sha256()

    for batch in training_folds(data, cache, location):

        all_paths.extend(batch.paths)

        for path, sample, length, label in zip(
            batch.paths,
            batch.spikes,
            batch.lengths,
            batch.labels,
            strict=True,
        ):

            name = str(path)

            raw.update(name.encode() + b"\0")

            raw.update(
                np.asarray([length], dtype="<i8").tobytes()
            )

            raw.update(
                np.asarray(
                    sample.end_spikes, dtype="<i8"
                ).tobytes()
            )

            raw.update(
                np.asarray(
                    sample.spike_times, dtype="<f8"
                ).tobytes()
            )

            if name in wanted:

                require(
                    name not in selected,
                    "Duplicate training recording",
                )

                selected[name] = (
                    PreprocessedSpikes(
                        sample.end_spikes.copy(),
                        sample.spike_times.copy(),
                    ),
                    int(length),
                    int(label),
                )

    check_hash("raw", raw)

    np.testing.assert_array_equal(
        np.asarray(all_paths), original_paths
    )

    require(
        set(selected) == wanted,
        "Missing training probes",
    )

    spikes = [selected[name][0] for name in names]

    lengths = np.asarray(
        [selected[name][1] for name in names],
        dtype=np.int64,
    )

    y = np.asarray(
        [selected[name][2] for name in names],
        dtype=np.int64,
    )

    np.testing.assert_array_equal(
        y[REFERENCE_ROWS], labels
    )

    ids = opaque_ids(names)

    validate_raw_inputs(ids, spikes, lengths)

    print("Training recordings verified:", len(all_paths))
    print("Selected recordings:", len(ids))
    print("Reference label alignment PASS")
    print("Training-only input selection PASS")

    return ids, spikes, lengths


def opaque_ids(names):

    return tuple(
        hashlib.sha256(name.encode()).hexdigest()
        for name in names
    )


def pack_inputs(ids, spikes, lengths):

    stream = io.BytesIO()

    np.savez_compressed(
        stream,
        recording_ids=np.asarray(ids, dtype=str),
        lengths=lengths,
        end_spikes=np.stack([
            sample.end_spikes for sample in spikes
        ]),
        spike_times=np.concatenate([
            sample.spike_times for sample in spikes
        ]),
    )

    return stream.getvalue()


def unpack_inputs(content):

    with np.load(
        io.BytesIO(content), allow_pickle=False
    ) as z:

        require(
            set(z.files) == {
                "recording_ids",
                "lengths",
                "end_spikes",
                "spike_times",
            },
            "Unexpected inference archive contents",
        )

        ids = tuple(map(str, z["recording_ids"]))
        lengths = z["lengths"]
        ends = z["end_spikes"]
        times = z["spike_times"]

    require(len(ids) == 33, "Incorrect recording count")

    require(
        ends.shape == (33, 34 * 34 * 2),
        "Incorrect raw spike layout",
    )

    boundaries = np.cumsum(
        ends[:, -1], dtype=np.int64
    )

    require(
        boundaries[-1] == len(times),
        "Incorrect archived spike count",
    )

    parts = np.split(times, boundaries[:-1])

    spikes = [
        PreprocessedSpikes(end, part)
        for end, part in zip(ends, parts, strict=True)
    ]

    validate_raw_inputs(ids, spikes, lengths)

    return ids, spikes, lengths


def verify_temporal(root, names, spikes, lengths, samples):

    section("CHECKING TEMPORAL QUANTIZATION")

    archive = TemporalReference(
        root / "temporal_training.npz"
    )

    index = {
        str(name): i
        for i, name in enumerate(archive.paths)
    }

    reference = archive.original[
        [index[name] for name in names]
    ]

    slots, _, _ = ft.input_layout("temporal")

    calculated = np.stack([
        np.diff(
            np.asarray(sample.end_spikes, dtype=np.int64),
            prepend=0,
        )[slots]
        for sample in samples
    ])

    changed = np.argwhere(calculated != reference)

    require(
        len(changed) <= 1,
        "Unexpected temporal feature differences",
    )

    for row, channel in changed:

        require(
            names[row] == EXTRA and int(channel) == 11363,
            "Unexpected temporal difference location",
        )

        sample = spikes[row]

        frames = ft.frames_from_cache(
            sample.end_spikes,
            sample.spike_times,
            lengths[row],
        )

        views = ft.motion_views(frames)

        next(views)

        transformed = dict(
            zip(ft.ARMS, views, strict=True)
        )

        raw = ft.scaled_features(
            transformed["center_scale"], ft.BINS
        ).reshape(-1)

        distance = verify_rounding(
            raw[channel - ft.PREFIX],
            calculated[row, channel],
            reference[row, channel],
        )

        print("Verified rounding difference:", names[row])
        print("Channel:", int(channel))
        print("Boundary distance:", distance)

    print("Temporal differences:", len(changed))
    print("Archived feature replacement: NO")
    print("Temporal input verification PASS")


def prepare(args):

    names, labels, references, original_paths = (
        verify_training(args.training)
    )

    location = (
        "local" if args.mode == "check" else "artemis"
    )

    ids, spikes, lengths = collect_inputs(
        args.data,
        args.cache,
        location,
        names,
        labels,
        original_paths,
    )

    section("VERIFYING LABEL-FREE INPUT ARCHIVE")

    content = pack_inputs(ids, spikes, lengths)

    restored_ids, restored, restored_lengths = (
        unpack_inputs(content)
    )

    require(restored_ids == ids, "Recording identity mismatch")

    np.testing.assert_array_equal(
        restored_lengths, lengths
    )

    for before, after in zip(spikes, restored, strict=True):

        np.testing.assert_array_equal(
            before.end_spikes, after.end_spikes
        )

        np.testing.assert_array_equal(
            before.spike_times, after.spike_times
        )

    print("Archive roundtrip PASS")
    print("Opaque recording identities PASS")
    print("Labels stored in GPU input archive: NO")

    section("VERIFYING ALL INFERENCE INPUTS")

    actual_ids, prepared = prepare_inputs(
        ids, restored, restored_lengths
    )

    require(actual_ids == ids, "Input ordering mismatch")

    require(
        net.model.INFERENCE_BATCH_SIZE == 32,
        "Unexpected inference batch size",
    )

    total_views = 0

    for branch in net.BRANCHES:

        samples = prepared[branch]

        capacity = inference_buffer(branch, samples)

        offsets = set()

        for offset, view in inference_views(branch, samples):

            require(
                offset not in offsets,
                "Duplicate inference view",
            )

            offsets.add(offset)

            require(
                len(view) == 33,
                "Incomplete inference view",
            )

            check_batch_padding(branch, view)

        require(
            offsets == expected_offsets(branch),
            "Incorrect inference views",
        )

        total_views += len(offsets) * len(net.SEEDS)

        print(
            f"{branch:10s} "
            f"Recordings={len(samples)} "
            f"Views={len(offsets)} "
            f"Buffer={capacity} PASS"
        )

    require(total_views == 22, "Incorrect view count")

    verify_temporal(
        args.training,
        names,
        restored,
        restored_lengths,
        prepared["temporal"],
    )

    section("FINAL GPU PROBE PLAN")

    for task, (branch, seed) in enumerate(MODELS):

        print(
            f"Task {task}: {run_name(branch, seed)} "
            f"Views={len(expected_offsets(branch))}"
        )

    print("Models:", len(references))
    print("Unique training recordings:", len(ids))
    print("Reference recordings: 32")
    print("Reference class comparisons: 192")
    print("Model-view groups:", total_views)
    print("Total recording-view predictions:", total_views * len(ids))
    print("Inference batch size: 32")
    print("Batches per view: 2")
    print("Final batch real recordings: 1")
    print("Final batch padding: 31")
    print("Input archive SHA256:", hashlib.sha256(content).hexdigest())

    if args.mode == "prepare":

        target = args.run / "probe_inputs.npz"

        with target.open("xb") as stream:
            stream.write(content)

        print("Saved input archive:", target)

    print("GPU compilation: NO")
    print("New training: NO")
    print("Official test accessed: NO")
    print("FINAL INFERENCE PROBE PREFLIGHT PASS")


def experiment_id(run, content):

    return run.name + "_" + hashlib.sha256(content).hexdigest()


def worker(args):

    require(
        bool(os.environ.get("SLURM_JOB_ID")),
        "Slurm allocation required",
    )

    task = int(os.environ["SLURM_ARRAY_TASK_ID"])

    require(
        0 <= task < len(MODELS),
        "Invalid GPU task",
    )

    branch, seed = MODELS[task]

    content = (args.run / "probe_inputs.npz").read_bytes()

    ids, spikes, lengths = unpack_inputs(content)

    destination = (
        args.run / f"{run_name(branch, seed)}.npz"
    )

    require(
        not destination.exists(),
        "Prediction archive already exists",
    )

    result = predict_model(
        args.training,
        branch,
        seed,
        ids,
        spikes,
        lengths,
    )

    require(
        result.key == (branch, seed)
        and result.recording_ids == ids,
        "GPU model or recording mismatch",
    )

    identity = experiment_id(args.run, content)

    with destination.open("xb") as stream:
        write_readout(stream, result, identity)

    restored = read_readout(destination, identity)

    require(
        restored.key == result.key
        and restored.recording_ids == ids,
        "Saved prediction metadata mismatch",
    )

    for offset in result.views:

        np.testing.assert_array_equal(
            restored.views[offset],
            result.views[offset],
        )

    marker = destination.with_suffix(".complete")

    with marker.open("x") as stream:
        stream.write("PASS\n")

    print("Saved GPU predictions:", destination)
    print("GPU prediction archive verification PASS")


def summary(args):

    names, _, references, _ = verify_training(args.training)

    content = (args.run / "probe_inputs.npz").read_bytes()

    ids, _, _ = unpack_inputs(content)

    require(
        ids == opaque_ids(names),
        "Probe identity or order mismatch",
    )

    identity = experiment_id(args.run, content)

    section("COMPARING GPU PREDICTIONS WITH TRAINING REFERENCES")

    results = []
    changes = 0
    comparisons = 0
    view_count = 0

    for branch, seed in MODELS:

        name = run_name(branch, seed)

        path = args.run / f"{name}.npz"

        require(
            path.with_suffix(".complete").read_text().strip()
            == "PASS",
            f"Incomplete model {name}",
        )

        result = read_readout(path, identity)

        require(
            result.key == (branch, seed)
            and result.recording_ids == ids,
            f"Incorrect prediction identity {name}",
        )

        current = result.views[ORIGINAL][REFERENCE_ROWS]

        reference = references[result.key]

        different = np.flatnonzero(
            current.argmax(axis=1)
            != reference.argmax(axis=1)
        )

        delta = np.abs(current - reference)

        print(
            f"{name:18s} "
            f"Matched={32 - len(different)}/32 "
            f"MaxDelta={delta.max():.9f} "
            f"MeanDelta={delta.mean():.9f}"
        )

        for i in different:

            print(
                "Mismatch:",
                names[REFERENCE_ROWS[i]],
                "reference=", int(reference[i].argmax()),
                "current=", int(current[i].argmax()),
            )

        changes += len(different)
        comparisons += len(reference)
        view_count += len(result.views)

        results.append(result)

    combined = combine_models(results)

    require(
        combined["recording_ids"] == ids,
        "Ensemble recording mismatch",
    )

    require(
        combined["scores"].shape == (33, 11)
        and np.isfinite(combined["scores"]).all(),
        "Invalid final ensemble scores",
    )

    require(
        view_count == 22 and comparisons == 192,
        "Incomplete GPU comparison",
    )

    section("FINAL GPU INFERENCE VERIFICATION")

    print("Models:", len(results))
    print("Model-view groups:", view_count)
    print("Recordings:", len(ids))
    print("Reference comparisons:", comparisons)
    print("Reference prediction changes:", changes)
    print("Ensemble score shape:", combined["scores"].shape)
    print("Official test accessed: NO")
    print("New training: NO")

    require(
        changes == 0,
        "GPU predictions differ from reload references",
    )

    print("All 192 reference predictions reproduced PASS")
    print("All 22 model-view groups PASS")
    print("Final ensemble fusion PASS")
    print("FINAL EVENTPROP GPU PROBE PASS")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=("check", "prepare", "worker", "summary"),
    )

    parser.add_argument("training", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--run", type=Path)

    args = parser.parse_args()

    args.training = args.training.resolve()

    print("Environment:", check_environment())
    print("Mode:", args.mode)

    if args.mode in ("check", "prepare"):

        if args.data is None or args.cache is None:
            parser.error("--data and --cache are required")

    if args.mode != "check":

        if args.run is None or not args.run.is_dir():
            parser.error("An existing experiment directory is required")

        args.run = args.run.resolve()

    if args.mode in ("check", "prepare"):
        prepare(args)

    elif args.mode == "worker":
        worker(args)

    else:
        summary(args)


if __name__ == "__main__":
    main()
