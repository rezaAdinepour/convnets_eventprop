"""GPU inference and score fusion for the final EventProp ensemble."""

import contextlib
import os
import sys
import tempfile

from dataclasses import dataclass
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import networks as net

from final_models import (
    check_environment,
    load_final_model,
)

from inference_inputs import (
    prepare_inputs,
    inference_buffer,
    inference_views,
)

from fusion import (
    GRID2,
    fuse,
    grid2,
    scores_array,
)

from ml_genn.utils.data import calc_max_spikes


MODELS = tuple(
    (branch, seed)
    for branch in net.BRANCHES
    for seed in net.SEEDS
)

ORIGINAL = (0, 0)


def expected_offsets(branch):

    if branch not in net.BRANCHES:
        raise ValueError(f"Unknown branch {branch}")

    if branch == "regup":
        return set(GRID2)

    return {ORIGINAL}


@dataclass(frozen=True)
class ModelReadout:

    branch: str
    seed: int
    recording_ids: tuple
    views: dict

    @property
    def key(self):

        return self.branch, self.seed

    def validate(self):

        if self.key not in MODELS:

            raise ValueError(
                f"Unexpected model {self.key}"
            )

        ids = self.recording_ids

        if not ids or len(set(ids)) != len(ids):

            raise ValueError(
                "Missing or duplicate recording IDs"
            )

        if any(
            not isinstance(name, str) or not name
            for name in ids
        ):

            raise ValueError(
                "Invalid recording identity"
            )

        expected = expected_offsets(self.branch)

        if set(self.views) != expected:

            raise ValueError(
                f"Incorrect inference views for {self.key}"
            )

        for offset, logits in self.views.items():

            values = scores_array(logits)

            if values.shape != (len(ids), 11):

                raise ValueError(
                    f"Invalid logits shape at {offset}"
                )

    def reduced_scores(self):

        self.validate()

        if self.branch == "regup":

            return grid2(self.views)

        return scores_array(
            self.views[ORIGINAL]
        )


def combine_models(readouts):

    runs = {}

    for result in readouts:

        if result.key in runs:

            raise ValueError(
                f"Duplicate model {result.key}"
            )

        runs[result.key] = (
            result.recording_ids,
            result.reduced_scores(),
        )

    if set(runs) != set(MODELS):

        raise ValueError(
            "All six trained models are required"
        )

    combined = fuse(runs)

    scores = scores_array(combined["scores"])

    n = len(combined["recording_ids"])

    if scores.shape != (n, 11):

        raise ValueError(
            "Invalid ensemble score shape"
        )

    predictions = combined["prediction"]

    if predictions.shape != (n,):

        raise ValueError(
            "Invalid prediction shape"
        )

    if np.any(
        (predictions < 0) | (predictions >= 11)
    ):

        raise ValueError(
            "Invalid predicted classes"
        )

    return combined


def write_readout(stream, result, experiment_id):

    result.validate()

    if not experiment_id:
        raise ValueError("Missing experiment identity")

    offsets = tuple(sorted(result.views))

    logits = np.stack([
        scores_array(result.views[offset])
        for offset in offsets
    ])

    np.savez_compressed(
        stream,
        schema_version=np.int64(1),
        experiment_id=str(experiment_id),
        branch=result.branch,
        seed=np.int64(result.seed),
        checkpoint=np.int64(net.CHECKPOINT),
        recording_ids=np.asarray(
            result.recording_ids, dtype=str
        ),
        offsets=np.asarray(
            offsets, dtype=np.int64
        ),
        logits=logits,
    )


def read_readout(source, experiment_id):

    with np.load(
        source,
        allow_pickle=False,
    ) as z:

        if int(z["schema_version"].item()) != 1:

            raise ValueError(
                "Unexpected prediction archive schema"
            )

        if z["experiment_id"].item() != experiment_id:

            raise ValueError(
                "Prediction experiment mismatch"
            )

        if int(z["checkpoint"].item()) != net.CHECKPOINT:

            raise ValueError(
                "Prediction checkpoint mismatch"
            )

        branch = str(z["branch"].item())

        seed = int(z["seed"].item())

        archived_ids = z["recording_ids"]

        if archived_ids.ndim != 1:

            raise ValueError(
                "Invalid recording ID array"
            )

        ids = tuple(str(x) for x in archived_ids)

        offsets = z["offsets"]
        logits = z["logits"]

        if (
            offsets.ndim != 2
            or offsets.shape[1] != 2
            or not np.issubdtype(
                offsets.dtype, np.integer
            )
        ):

            raise ValueError(
                "Invalid archived offsets"
            )

        keys = tuple(
            tuple(map(int, offset))
            for offset in offsets
        )

        if len(set(keys)) != len(keys):

            raise ValueError(
                "Duplicate archived offsets"
            )

        if logits.shape != (
            len(keys), len(ids), 11
        ):

            raise ValueError(
                "Invalid archived logits"
            )

        views = {
            key: np.asarray(
                value, dtype=np.float64
            ).copy()
            for key, value in zip(
                keys, logits, strict=True
            )
        }

    result = ModelReadout(
        branch,
        seed,
        ids,
        views,
    )

    result.validate()

    return result


def predict_model(
    training_root,
    branch,
    seed,
    recording_ids,
    spikes,
    lengths,
):
    """Run one trained model in an independent GPU process."""

    if not os.environ.get("SLURM_JOB_ID"):

        raise RuntimeError(
            "GPU inference requires a Slurm allocation"
        )

    if (branch, seed) not in MODELS:

        raise ValueError(
            f"Unexpected model {(branch, seed)}"
        )

    check_environment()

    training_root = Path(
        training_root
    ).resolve()

    ids, prepared = prepare_inputs(
        recording_ids,
        spikes,
        lengths,
        branches=(branch,),
    )

    samples = prepared[branch]

    capacity = inference_buffer(
        branch,
        samples,
    )

    network = load_final_model(
        training_root,
        branch,
        seed,
        input_buffer=capacity,
    )

    input_population = network.populations[0]

    output_population = network.populations[-1]

    print("Branch:", branch, flush=True)
    print("Seed:", seed, flush=True)
    print("Recordings:", len(ids), flush=True)
    print("Checkpoint:", net.CHECKPOINT, flush=True)
    print("Input buffer:", capacity, flush=True)

    views = {}

    with tempfile.TemporaryDirectory(
        prefix="dvs_final_inference_",
        dir="/tmp",
    ) as work:

        print(
            "Compilation directory:",
            work,
            flush=True,
        )

        with contextlib.chdir(work):

            compiled = net.compile_inference(
                network,
                branch,
                seed,
            )

            with compiled:

                for offset, view in inference_views(
                    branch,
                    samples,
                ):

                    if offset in views:

                        raise ValueError(
                            f"Repeated view {offset}"
                        )

                    if len(view) != len(ids):

                        raise ValueError(
                            "Incomplete inference input"
                        )

                    required = (
                        net.model.INFERENCE_BATCH_SIZE
                        * int(calc_max_spikes(view))
                    )

                    if required > capacity:

                        raise ValueError(
                            "Inference spike buffer overflow"
                        )

                    output, _ = compiled.predict(
                        {input_population: view},
                        output_population,
                        callbacks=[],
                    )

                    logits = scores_array(
                        output[output_population]
                    ).copy()

                    if logits.shape != (len(ids), 11):

                        raise ValueError(
                            "Incomplete GPU predictions"
                        )

                    views[offset] = logits

                    print(
                        f"View {offset} "
                        f"shape={logits.shape} "
                        f"min={logits.min():.6f} "
                        f"max={logits.max():.6f} PASS",
                        flush=True,
                    )

                    del view

    result = ModelReadout(
        branch,
        seed,
        ids,
        views,
    )

    result.validate()

    print(
        f"GPU inference complete "
        f"{branch} seed={seed}",
        flush=True,
    )

    return result
