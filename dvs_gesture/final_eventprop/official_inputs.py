"""Verified recording inputs for the frozen EventProp ensemble."""

import argparse
import hashlib
import io
import os
import re
import sys
import tarfile
import tempfile

from importlib.metadata import version
from pathlib import Path, PurePosixPath

import numpy as np

from numpy.lib.recfunctions import unstructured_to_structured
from tonic.datasets import DVSGesture
from tonic import transforms


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import data
import networks as net

from preprocessing import (
    training_folds,
    training_index,
    verify_configuration,
)

from final_models import check_environment

from inference_inputs import (
    validate_raw_inputs,
    prepare_inputs,
    inference_views,
    inference_buffer,
)

from probe_final import pack_inputs

from check_inference_inputs import check_batch_padding

from ml_genn.utils.data import PreprocessedSpikes


TEST_SIZE = 264

CROP_MS = 4000

ARCHIVES = {
    "train": {
        "directory": "ibmGestureTrain",
        "sha256": (
            "7ca8fba75f8bef5f89ab22282c157b93"
            "e65826e488bfe4aa2c6040f833e5bbb7"
        ),
        "count": 1077,
        "subjects": frozenset(range(1, 24)),
    },
    "test": {
        "directory": "ibmGestureTest",
        "sha256": (
            "c6bfdf5812c33289047e5321b69e12fc"
            "e1c824c4fd1da081c873143b7db44f57"
        ),
        "count": 264,
        "subjects": frozenset(range(24, 30)),
    },
}


def require(condition, message):

    if not condition:
        raise ValueError(message)


def section(title):

    print()
    print("=" * 72)
    print(title)
    print("=" * 72, flush=True)


def verify_input_configuration():

    environment = check_environment()

    environment["tonic"] = version("tonic")

    require(
        environment["tonic"] == "1.5.0",
        "Unexpected Tonic version",
    )

    verify_configuration()

    require(
        net.SELECTION["preprocessing"]["crop_ms"] == CROP_MS,
        "Unexpected crop duration",
    )

    require(
        net.TIMESTEPS["regup"] == 3999,
        "Unexpected Regup simulation length",
    )

    require(
        net.model.INFERENCE_BATCH_SIZE == 32,
        "Unexpected inference batch size",
    )

    require(
        ARCHIVES["train"]["subjects"].isdisjoint(
            ARCHIVES["test"]["subjects"]
        ),
        "Training and test subjects overlap",
    )

    print("Environment:", environment)
    print("Frozen preprocessing settings PASS")
    print("Subject separation configuration PASS")


def verified_records(data_root, split):

    require(split in ARCHIVES, "Unknown dataset split")

    spec = ARCHIVES[split]

    folder = spec["directory"]

    archive = (
        Path(data_root)
        / "DVSGesture"
        / f"{folder}.tar.gz"
    )

    require(
        archive.is_file() and not archive.is_symlink(),
        f"Missing or unexpected archive: {archive}",
    )

    names = set()
    identifiers = set()
    subjects = set()

    with archive.open("rb") as source:

        digest = hashlib.file_digest(
            source, "sha256"
        ).hexdigest()

        require(
            digest == spec["sha256"],
            f"Archive checksum mismatch: {split}",
        )

        source.seek(0)

        print(f"{split} archive SHA256 PASS", flush=True)

        with tarfile.open(
            fileobj=source,
            mode="r|gz",
        ) as bundle:

            for member in bundle:

                if not member.name.endswith(".npy"):
                    continue

                path = PurePosixPath(member.name)

                require(
                    member.isfile()
                    and not path.is_absolute()
                    and len(path.parts) == 3
                    and path.parts[0] == folder
                    and ".." not in path.parts,
                    "Invalid archive member",
                )

                match = re.fullmatch(
                    r"user([0-9]{2})_(.+)",
                    path.parts[1],
                )

                require(
                    match is not None,
                    "Invalid subject identifier",
                )

                subject = int(match.group(1))

                require(
                    subject in spec["subjects"],
                    "Unexpected subject in dataset split",
                )

                relative = path.relative_to(
                    folder
                ).as_posix()

                require(
                    relative not in names,
                    "Duplicate recording path",
                )

                names.add(relative)
                subjects.add(subject)

                stream = bundle.extractfile(member)

                require(
                    stream is not None,
                    "Unreadable recording",
                )

                with stream:
                    payload = stream.read()

                require(
                    len(payload) == member.size
                    and len(payload) > 0,
                    "Incomplete recording",
                )

                identity = hashlib.sha256(
                    payload
                ).hexdigest()

                require(
                    identity not in identifiers,
                    "Duplicate recording content",
                )

                identifiers.add(identity)

                yield identity, relative, payload

    require(
        len(names) == spec["count"],
        "Unexpected recording count",
    )

    require(
        subjects == spec["subjects"],
        "Incomplete subject coverage",
    )

    print(f"{split} recordings verified:", len(names))
    print(f"{split} subjects verified:", len(subjects))


def decode_events(payload):

    values = np.load(
        io.BytesIO(payload),
        allow_pickle=False,
    )

    require(
        isinstance(values, np.ndarray)
        and values.ndim == 2
        and values.shape[1] == 4
        and len(values) > 0,
        "Invalid event matrix",
    )

    require(
        values.dtype.kind in "fiu"
        and np.isfinite(values).all(),
        "Non-finite or invalid raw events",
    )

    xy = values[:, :2]

    require(
        np.all(xy >= 0)
        and np.all(xy < 128)
        and np.all(xy == np.floor(xy)),
        "Invalid event coordinates",
    )

    polarity = values[:, 2]

    require(
        np.all((polarity == 0) | (polarity == 1)),
        "Invalid event polarity",
    )

    timestamps = values[:, 3]

    require(
        timestamps.min() >= 0
        and timestamps.max() < np.iinfo(np.int64).max / 1000
        and np.all(timestamps[1:] >= timestamps[:-1]),
        "Invalid event timestamps",
    )

    if values.dtype.kind in "iu":
        values = values.astype(np.float64)

    # Preserve Tonic's multiply-before-cast semantics.
    values[:, 3] *= 1000

    events = unstructured_to_structured(
        values,
        dtype=DVSGesture.dtype,
    )

    require(
        events.dtype.names == ("x", "y", "p", "t"),
        "Invalid structured event layout",
    )

    require(
        np.all(events["t"][1:] >= events["t"][:-1]),
        "Non-monotonic decoded timestamps",
    )

    return events


def pack_batch(rows):

    require(
        len(rows) == TEST_SIZE,
        "Expected exactly 264 recordings",
    )

    ordered = sorted(rows, key=lambda row: row[0])

    ids = tuple(row[0] for row in ordered)

    require(
        len(set(ids)) == TEST_SIZE
        and all(
            re.fullmatch(r"[0-9a-f]{64}", name)
            for name in ids
        ),
        "Invalid or duplicate recording identities",
    )

    spikes = [row[1] for row in ordered]

    lengths = np.asarray(
        [row[2] for row in ordered],
        dtype=np.int64,
    )

    validate_raw_inputs(ids, spikes, lengths)

    return pack_inputs(ids, spikes, lengths)


def unpack_batch(content):

    with np.load(
        io.BytesIO(content),
        allow_pickle=False,
    ) as archive:

        require(
            set(archive.files) == {
                "recording_ids",
                "lengths",
                "end_spikes",
                "spike_times",
            },
            "Unexpected fields in inference archive",
        )

        ids = tuple(map(str, archive["recording_ids"]))
        lengths = archive["lengths"]
        ends = archive["end_spikes"]
        times = archive["spike_times"]

    require(
        len(ids) == TEST_SIZE
        and len(set(ids)) == TEST_SIZE
        and ids == tuple(sorted(ids)),
        "Recording count or order mismatch",
    )

    require(
        all(
            re.fullmatch(r"[0-9a-f]{64}", name)
            for name in ids
        ),
        "Unexpected recording identifier",
    )

    require(
        ends.shape == (TEST_SIZE, 34 * 34 * 2)
        and ends.dtype.kind in "iu",
        "Unexpected spike matrix",
    )

    require(
        times.ndim == 1
        and lengths.shape == (TEST_SIZE,),
        "Invalid spike archive dimensions",
    )

    boundaries = np.cumsum(
        ends[:, -1],
        dtype=np.int64,
    )

    require(
        np.all(np.diff(boundaries, prepend=0) > 0)
        and boundaries[-1] == len(times),
        "Invalid spike boundaries",
    )

    parts = np.split(times, boundaries[:-1])

    spikes = [
        PreprocessedSpikes(end, part)
        for end, part in zip(ends, parts, strict=True)
    ]

    validate_raw_inputs(ids, spikes, lengths)

    return ids, spikes, lengths


def encode_official(data_root, run):

    require(
        bool(os.environ.get("SLURM_JOB_ID")),
        "Official encoding requires Slurm",
    )

    verify_input_configuration()

    run = Path(run).resolve()

    require(run.is_dir(), "Missing experiment directory")

    destination = run / "official_inputs.npz"

    require(
        not destination.exists(),
        "Official input archive already exists",
    )

    rows = []

    with tempfile.TemporaryDirectory(
        prefix="dvs_official_encoding_",
        dir="/tmp",
    ) as temporary:

        downsampler = data.create_downsampler(
            Path(temporary) / "evdownsampling_genn",
            data.EVDOWNSAMPLING_PARAMS,
        )

        try:

            for number, (identity, _, payload) in enumerate(
                verified_records(data_root, "test"),
                start=1,
            ):

                events = decode_events(payload)

                cropped = data.crop_events(
                    events, CROP_MS
                )

                spikes, length = data.encode_gesture(
                    cropped,
                    "evdownsampling",
                    trial_ms=None,
                    downsampler=downsampler,
                )

                rows.append(
                    (identity, spikes, length)
                )

                if number % 10 == 0 or number == TEST_SIZE:

                    print(
                        f"Encoded {number}/{TEST_SIZE}",
                        flush=True,
                    )

        finally:

            downsampler.model.unload()

    content = pack_batch(rows)

    ids, spikes, lengths = unpack_batch(content)

    with destination.open("xb") as stream:
        stream.write(content)

    digest = hashlib.sha256(content).hexdigest()

    require(
        hashlib.sha256(
            destination.read_bytes()
        ).hexdigest() == digest,
        "Saved input checksum mismatch",
    )

    print("Official recordings:", len(ids))
    print("Maximum duration:", int(lengths.max()))

    print(
        "Total spikes:",
        sum(len(sample.spike_times) for sample in spikes),
    )

    print("Input archive SHA256:", digest)
    print("Labels stored in inference archive: NO")
    print("Training performed: NO")
    print("OFFICIAL INPUT ENCODING PASS")

    return digest


class OfflineTrainingReference(DVSGesture):

    def __init__(self, path):

        self.data = [str(path)]
        self.targets = [None]

        self.transform = None
        self.target_transform = None
        self.transforms = None


def check_rejection(name, operation):

    try:
        operation()
    except ValueError:
        print(name, "rejection PASS")
    else:
        raise AssertionError(
            f"Invalid input accepted: {name}"
        )


def check_local(data_root, cache):

    section("VERIFYING FROZEN INPUT SETTINGS")

    verify_input_configuration()

    paths, subjects, _ = training_index(data_root)

    require(
        len(paths) == 1077,
        "Incorrect training recording count",
    )

    require(
        set(subjects) == set(range(1, 24)),
        "Unexpected training subjects",
    )

    selected_index = np.linspace(
        0, len(paths) - 1, TEST_SIZE, dtype=np.int64
    )

    selected = {
        str(paths[index])
        for index in selected_index
    }

    require(
        len(selected) == TEST_SIZE,
        "Incorrect sample selection",
    )

    raw_checks = {
        str(paths[index])
        for index in selected_index[
            [0, 65, 131, 197, 263]
        ]
    }

    section("LOADING VERIFIED TRAINING CACHES")

    cached = {}

    for batch in training_folds(
        data_root, cache, "local"
    ):

        for path, sample, length in zip(
            batch.paths,
            batch.spikes,
            batch.lengths,
            strict=True,
        ):

            name = str(path)

            if name not in selected:
                continue

            cached[name] = (
                PreprocessedSpikes(
                    sample.end_spikes.copy(),
                    sample.spike_times.copy(),
                ),
                int(length),
            )

        print(
            f"Fold {batch.name} "
            f"N={len(batch.paths)} PASS",
            flush=True,
        )

    require(
        set(cached) == selected,
        "Incomplete selected training inputs",
    )

    section("VERIFYING RAW EVENT CONVERSION")

    rows = []
    checked = set()
    observed = set()

    for identity, relative, payload in verified_records(
        data_root, "train"
    ):

        observed.add(relative)

        if relative not in selected:
            continue

        sample, length = cached[relative]

        if relative in raw_checks:

            original_path = (
                Path(data_root)
                / "DVSGesture"
                / "ibmGestureTrain"
                / relative
            )

            reference = OfflineTrainingReference(
                original_path
            )

            expected, _ = reference[0]

            actual = decode_events(payload)

            np.testing.assert_array_equal(
                actual, expected
            )

            cropped = data.crop_events(
                actual, CROP_MS
            )

            expected_crop = data.crop_events(
                expected, CROP_MS
            )

            np.testing.assert_array_equal(
                cropped, expected_crop
            )

            filtered = transforms.Denoise(
                filter_time=data.DENOISE_US
            )(cropped)

            require(
                len(filtered) > 0,
                "Empty denoised recording",
            )

            duration = max(
                1,
                (
                    int(filtered["t"][-1])
                    - int(filtered["t"][0])
                ) // (data.BIN_MS * 1000),
            )

            require(
                duration == length,
                "Cached duration mismatch",
            )

            checked.add(relative)

            print(
                f"Tonic comparison {len(checked)}/5 "
                f"Events={len(actual)} "
                f"Duration={duration} PASS",
                flush=True,
            )

        rows.append((identity, sample, length))

    require(
        observed == set(map(str, paths)),
        "Training archive identity mismatch",
    )

    require(
        checked == raw_checks,
        "Incomplete raw input verification",
    )

    section("VERIFYING LABEL-FREE ARCHIVE")

    content = pack_batch(rows)

    ids, spikes, lengths = unpack_batch(content)

    ordered = sorted(rows, key=lambda row: row[0])

    for index, (identity, sample, length) in enumerate(
        ordered
    ):

        require(
            ids[index] == identity,
            "Recording identity mismatch",
        )

        require(
            lengths[index] == length,
            "Recording duration mismatch",
        )

        np.testing.assert_array_equal(
            spikes[index].end_spikes,
            sample.end_spikes,
        )

        np.testing.assert_array_equal(
            spikes[index].spike_times,
            sample.spike_times,
        )

    print("Training archive identities PASS")
    print("Raw event conversion PASS")
    print("Tonic compatibility PASS")
    print("Four-second crop PASS")
    print("Cached durations PASS")
    print("Spike archive roundtrip PASS")
    print("Label-free archive PASS")

    check_rejection(
        "Missing recording",
        lambda: pack_batch(rows[:-1]),
    )

    check_rejection(
        "Duplicate recording",
        lambda: pack_batch(rows[:-1] + [rows[0]]),
    )

    section("VERIFYING THREE INFERENCE REPRESENTATIONS")

    actual_ids, prepared = prepare_inputs(
        ids, spikes, lengths
    )

    require(
        actual_ids == ids,
        "Prepared sample order changed",
    )

    groups = 0

    for branch in net.BRANCHES:

        samples = prepared[branch]

        capacity = inference_buffer(branch, samples)

        offsets = set()

        for offset, view in inference_views(
            branch, samples
        ):

            require(
                len(view) == TEST_SIZE,
                "Incomplete inference view",
            )

            require(
                offset not in offsets,
                "Repeated inference view",
            )

            offsets.add(offset)

            check_batch_padding(branch, view)

        expected_views = 9 if branch == "regup" else 1

        require(
            len(offsets) == expected_views,
            "Incorrect view count",
        )

        groups += len(offsets) * len(net.SEEDS)

        print(
            f"{branch:10s} "
            f"N={len(samples)} "
            f"Views={len(offsets)} "
            f"Buffer={capacity} PASS",
            flush=True,
        )

    require(groups == 22, "Unexpected model-view count")

    batch_size = net.model.INFERENCE_BATCH_SIZE

    section("FINAL INPUT PIPELINE VERIFICATION")

    print("Source split: training only")
    print("Training archive recordings:", len(observed))
    print("Training subjects:", len(set(subjects)))
    print("Selected training recordings:", len(ids))
    print("Raw Tonic comparisons:", len(checked))
    print("Inference batch size:", batch_size)
    print(
        "Batches per view:",
        (len(ids) + batch_size - 1) // batch_size,
    )
    print("Last batch real recordings:", len(ids) % batch_size)
    print("Last batch padding:", (-len(ids)) % batch_size)
    print("Model-view groups:", groups)
    print("Planned recording-view predictions:", groups * len(ids))
    print("Input archive SHA256:", hashlib.sha256(content).hexdigest())
    print("Official test recordings accessed: NO")
    print("Official test labels accessed: NO")
    print("GPU compilation: NO")
    print("New GPU inference: NO")
    print("New training: NO")
    print("OFFICIAL INPUT PIPELINE LOCAL CHECK PASS")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=("check",),
    )

    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)

    args = parser.parse_args()

    check_local(args.data, args.cache)


if __name__ == "__main__":
    main()
