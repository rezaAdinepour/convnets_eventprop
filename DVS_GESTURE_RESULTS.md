# DVS Gesture classification with EventProp

## 1. Overview

This experiment evaluates convolutional spiking neural networks
trained with EventProp using GeNN and mlGeNN.

The selected method, `B_center_scale`, combines six trained networks
across three complementary input representations.

| Property | Value |
|---|---|
| Dataset | DVS Gesture |
| Gesture classes | 11 |
| Official training recordings | 1,077 |
| Official training subjects | 23 |
| Official test recordings | 264 |
| Official test subjects | 6 |
| Training seeds | 1 and 2 |
| Training epochs per model | 100 |
| Models in the final ensemble | 6 |
| Total trainable weights across six models | 1,779,424 |
| Selected checkpoint index | 99 |

The final result is an ensemble measurement.

The implementation uses fixed feature extraction, EventProp-trained
spiking classifiers and deterministic score fusion.

## 2. Main results

| Evaluation | Correct | Errors | Accuracy |
|---|---:|---:|---:|
| Subject-separated validation | 1,045 / 1,077 | 32 | 97.02878366% |
| Official test | 250 / 264 | 14 | 94.69696970% |

The difference between development validation accuracy and official
test accuracy is approximately 2.33 percentage points.

### Official test metrics

| Metric | Value |
|---|---:|
| Accuracy | 94.696970% |
| Balanced accuracy | 94.696970% |
| Macro precision | 95.228492% |
| Macro recall | 94.696970% |
| Macro F1 | 94.591457% |

## 3. Dataset and evaluation protocol

Model development used eight subject-separated validation folds
constructed exclusively from the official training split.

Each validation recording belongs to one held-out subject group.
The final validation accuracy pools all recording-level predictions.

Forty-eight validation models were used across the eight folds.

| Held-out subjects | Recordings | Correct |
|---|---:|---:|
| 01-03 | 153 | 150 |
| 04-06 | 154 | 150 |
| 07-09 | 143 | 142 |
| 10-12 | 99 | 87 |
| 13-15 | 154 | 150 |
| 16-18 | 143 | 138 |
| 19-20 | 88 | 88 |
| 21-23 | 143 | 140 |

The selected six final models were trained using all 1,077 training
recordings from subjects 1 through 23.

Official test evaluation used subjects 24 through 29.

The final preprocessing, network configurations, seeds, checkpoint
index and fusion rule were fixed before this ensemble was scored
on the official test split.

The test predictions were saved and hashed before the scoring
procedure loaded the ground-truth labels.

Earlier baseline experiments in this repository have their own
evaluation protocols. Their results are documented separately.

## 4. Event preprocessing

All three architectures share the same event preprocessing pipeline.

| Parameter | Value |
|---|---|
| Original sensor | 128 x 128 |
| Recording crop | First 4,000 ms |
| Denoising filter | 10,000 microseconds |
| Spatial downsampling | EvDownsampling |
| Downsampled resolution | 32 x 32 |
| Silent border | 1 pixel |
| Input tensor | 34 x 34 x 2 |
| Polarity channels | 2 |
| Simulation timestep | 1 ms |
| Threshold time constant | 420 ms |
| Accumulator time constant | 16 ms |
| Beta | 1.2 |

The official training split contains 68,566,143 encoded spikes.
The official test split contains 19,003,423 encoded spikes.

Implementation references include
[data.py](dvs_gesture/data.py),
[preprocessing.py](dvs_gesture/final_eventprop/preprocessing.py)
and [official_inputs.py](dvs_gesture/final_eventprop/official_inputs.py).

## 5. Network architectures

### 5.1 Regup

Regup receives the encoded event stream directly.

| Layer | Configuration |
|---|---|
| Input | 34 x 34 x 2 |
| Conv1 | 5 x 5 kernel, stride 2, 24 filters |
| Conv2 | 3 x 3 kernel, 24 filters |
| Conv3 | 2 x 2 sum pooling, 3 x 3 kernel, 16 filters |
| Hidden | 2 x 2 sum pooling, 3 x 3 convolution, 512 LIF neurons |
| Output | 11 leaky integrators |

The network contains 89,200 trainable weights.

Its spiking populations use a 50 ms membrane time constant.
The network uses exponential synapses with a 5 ms time constant
and a 20 ms output membrane time constant.

Training includes spatial shifts, zoom and rotation augmentation.

### 5.2 Spatial co-activity network

This branch constructs spatial activity and co-activity features
from the encoded event stream.

The representation includes 128 mean activity features and
positive and negative components of the upper triangular
zero-lag co-activity matrix.

The resulting 16,640 feature values are quantised and mapped
to a spatial spike input.

| Parameter | Value |
|---|---|
| Input shape | 4 x 4 x 3,152 |
| Convolution | 3 x 3, 16 filters |
| Spiking neurons | 256 |
| Output neurons | 11 |
| Trainable weights | 456,704 |
| Simulation timesteps | 128 |
| Spike encoding window | 96 |

### 5.3 Temporal motion network

This branch uses directed temporal correlations with per-recording
spatial centering and scale normalisation.

The spatial geometry is estimated from the event distribution
within each recording.

| Parameter | Value |
|---|---|
| Time bin | 20 ms |
| Temporal lags | 20, 80 and 160 ms |
| Directed pair groups per lag and sign | 2,896 |
| Input shape | 4 x 4 x 2,368 |
| Convolution | 3 x 3, 16 filters |
| Spiking neurons | 256 |
| Output neurons | 11 |
| Trainable weights | 343,808 |
| Simulation timesteps | 128 |
| Spike encoding window | 96 |

The temporal representation contains six correlation blocks.
Nearby directed pairs retain their individual identities.
Distant pairs are pooled using a coarser spatial grid.

Horizontal reflection augmentation uses a fixed feature permutation
and the corresponding gesture label mapping.

The temporal training set contains 2,154 examples generated
from 1,077 unique recordings.

Inference uses the original temporal representation.

Both feature-based architectures use 20 ms spiking membrane
time constants and 5 ms exponential synapses.

The geometry and feature extraction code is available in
[features.py](dvs_gesture/final_eventprop/features.py)
and [motion_grid.py](dvs_gesture/mirror_tta/motion_grid.py).

## 6. EventProp training

All three architectures use the mlGeNN `EventPropCompiler`.
The final classifiers use sparse categorical cross-entropy,
Adam optimisation and an exponentially weighted voltage readout.

The fixed spatial and temporal representations are computed
before training the corresponding spiking classifiers.

| Parameter | Regup | Spatial | Temporal |
|---|---:|---:|---:|
| Epochs | 100 | 100 | 100 |
| Training seeds | 1, 2 | 1, 2 | 1, 2 |
| Batch size | 16 | 32 | 32 |
| Simulation steps | 3,999 | 128 | 128 |
| Learning rate | 0.012 peak | 0.001 | 0.001 |
| Gradient limit | 200 | 200 | 200 |
| Training examples | 1,077 | 1,077 | 2,154 |
| Batches per epoch | 68 | 34 | 68 |

Regup uses five warm-up epochs followed by cosine decay.
Its spike-count regulariser uses a target of 100.
The convolutional penalty acts above the target.

The feature-based networks use constant learning rates
and zero spike-count regularisation strength.

The final training experiment comprises 600 model epochs
and 34,000 training batches.

The selected checkpoint is index 99, corresponding to the
completion of epoch 100.

Relevant implementation functions are `compile_for_training`
in [model.py](dvs_gesture/model.py), `training_options`
in [networks.py](dvs_gesture/final_eventprop/networks.py)
and `train_model` in
[train_final.py](dvs_gesture/final_eventprop/train_final.py).

## 7. Inference and score fusion

Each Regup network processes nine spatial views using horizontal
and vertical offsets from the set {-2, 0, 2}.

The separable Grid2 weights are

    1  2  1
    2  4  2
    1  2  1

The weighted sum is divided by 16.

Each Spatial and Temporal network processes one original view.

| Branch | Models | Views per model | Total views |
|---|---:|---:|---:|
| Regup | 2 | 9 | 18 |
| Spatial | 2 | 1 | 2 |
| Temporal | 2 | 1 | 2 |
| Total | 6 | | 22 |

Official inference therefore produces 5,808 recording-view
predictions across the 264 test recordings.

For each recording, `unit` subtracts the mean class score
and L2-normalises the centered vector.

The two seeds are averaged within each architecture.

    R = unit(mean_regup_grid2)
    S = unit(mean_spatial)
    T = unit(mean_temporal)

    B = unit(R + S)

    final_scores = B + T
    prediction = argmax(final_scores)

The fusion rule has no fitted parameters.

See [fusion.py](dvs_gesture/final_eventprop/fusion.py)
and [infer_final.py](dvs_gesture/final_eventprop/infer_final.py).

## 8. Validation component results

| Component | Correct | Validation accuracy |
|---|---:|---:|
| Regup Grid2 | 977 / 1,077 | 90.714949% |
| Spatial ensemble B | 1,003 / 1,077 | 93.129062% |
| Center Scale | 1,035 / 1,077 | 96.100279% |
| Final ensemble | 1,045 / 1,077 | 97.028784% |

These component results use the development validation folds.

## 9. Official test results by class

| ID | Gesture | Correct | Precision | Recall | F1 |
|---:|---|---:|---:|---:|---:|
| 0 | Hand clapping | 24/24 | 82.76% | 100.00% | 90.57% |
| 1 | Right hand wave | 24/24 | 100.00% | 100.00% | 100.00% |
| 2 | Left hand wave | 24/24 | 96.00% | 100.00% | 97.96% |
| 3 | Right arm cw | 24/24 | 100.00% | 100.00% | 100.00% |
| 4 | Right arm ccw | 24/24 | 100.00% | 100.00% | 100.00% |
| 5 | Left arm cw | 24/24 | 100.00% | 100.00% | 100.00% |
| 6 | Left arm ccw | 24/24 | 100.00% | 100.00% | 100.00% |
| 7 | Arm roll | 23/24 | 100.00% | 95.83% | 97.87% |
| 8 | Air drums | 19/24 | 95.00% | 79.17% | 86.36% |
| 9 | Air guitar | 17/24 | 94.44% | 70.83% | 80.95% |
| 10 | Other gestures | 23/24 | 79.31% | 95.83% | 86.79% |

## 10. Official test results by subject

| Subject | Correct | Errors | Accuracy |
|---:|---:|---:|---:|
| 24 | 32/33 | 1 | 96.9697% |
| 25 | 20/22 | 2 | 90.9091% |
| 26 | 51/55 | 4 | 92.7273% |
| 27 | 44/44 | 0 | 100.0000% |
| 28 | 48/55 | 7 | 87.2727% |
| 29 | 55/55 | 0 | 100.0000% |

## 11. Confusion matrix and error analysis

Rows represent true classes and columns represent predicted classes.
Class indices follow the table in Section 9.

           0   1   2   3   4   5   6   7   8   9  10
      0   24   0   0   0   0   0   0   0   0   0   0
      1    0  24   0   0   0   0   0   0   0   0   0
      2    0   0  24   0   0   0   0   0   0   0   0
      3    0   0   0  24   0   0   0   0   0   0   0
      4    0   0   0   0  24   0   0   0   0   0   0
      5    0   0   0   0   0  24   0   0   0   0   0
      6    0   0   0   0   0   0  24   0   0   0   0
      7    0   0   0   0   0   0   0  23   0   0   1
      8    4   0   0   0   0   0   0   0  19   1   0
      9    1   0   1   0   0   0   0   0   0  17   5
     10    0   0   0   0   0   0   0   0   1   0  23

### Misclassification counts

| True gesture | Predicted gesture | Count |
|---|---|---:|
| Air guitar | Other gestures | 5 |
| Air drums | Hand clapping | 4 |
| Arm roll | Other gestures | 1 |
| Other gestures | Air drums | 1 |
| Air guitar | Left hand wave | 1 |
| Air drums | Air guitar | 1 |
| Air guitar | Hand clapping | 1 |

Air guitar and air drums account for 12 of the 14 errors.

Subject 28 accounts for seven errors.
All four air-drums-to-hand-clapping errors occur for this subject.

All four errors for subject 26 correspond to air guitar
classified as other gestures.

These observations describe the evaluated recordings.
Further evidence would be needed to establish their causes.

## 12. Software and hardware

| Component | Version or configuration |
|---|---|
| Python | 3.12.3 |
| mlGeNN | 3.0.0 |
| PyGeNN | 5.5.0 |
| NumPy | 2.5.5 |
| Tonic | 1.5.0 |
| CUDA Toolkit | 12.4.0 |
| Compute cluster | Artemis |
| GPU | NVIDIA A40 |
| Scheduler | Slurm |

The project dependencies are listed in
[requirements.txt](dvs_gesture/requirements.txt).

The Artemis environment is configured through
[env.sh](dvs_gesture/slurm/env.sh).

## 13. Training and inference workflow

Commands assume execution from the repository root.

### Training plan

    bash dvs_gesture/final_eventprop/full.sh plan

The existing Artemis environment requires the official training
dataset, eight verified event caches and the frozen temporal
training counts.

### GPU smoke training

Set `TEMPORAL_ARCHIVE` to the verified temporal training archive.

    bash -l dvs_gesture/final_eventprop/smoke.sh submit "$TEMPORAL_ARCHIVE"

### Full training

Set `SMOKE` to the completed smoke experiment directory.

    bash -l dvs_gesture/final_eventprop/full.sh submit "$SMOKE"

Set `TRAINING` to the resulting training experiment directory.

    bash "$TRAINING/dvs_gesture/final_eventprop/full.sh" status

    bash -l "$TRAINING/dvs_gesture/final_eventprop/full.sh" verify

The historical final training job used six independent GPU tasks,
with up to four concurrent GPUs.

### Inference verification

The original inference probe used 33 training recordings.
It compared 192 model predictions against saved reload references.

    bash dvs_gesture/final_eventprop/probe.sh plan "$TRAINING"

The final weights are pinned by
[final_weights.sha256](dvs_gesture/final_eventprop/final_weights.sha256).

The probe and official evaluation workflows verify the original
training job identity and checkpoint checksums.

### Official evaluation

The historical evaluation used three dependent Slurm stages.

| Stage | Resources | Operation |
|---|---|---|
| Encode | 1 GPU | Create label-free encoded inputs |
| Worker | 6 GPU tasks | Generate model readouts |
| Freeze | CPU | Combine and hash predictions |

Scoring was performed separately on a CPU allocation using
the previously recorded prediction digest.

The official evaluation launcher is
[official.sh](dvs_gesture/final_eventprop/official.sh).

The scoring implementation is
[official_eval.py](dvs_gesture/final_eventprop/official_eval.py).

The launcher checks the source changes since the inference probe.
The original submission was performed at the evaluation commit
recorded in Section 15. Subsequent documentation commits can
cause the strict submission check to reject a new run.

Use the retained experiment snapshot for status inspection.

    bash "$EVAL_RUN/dvs_gesture/final_eventprop/official.sh" status

## 14. Offline result reproduction

### Validation

Set `VALIDATION_BACKUP` to the archived validation directory.

    python -I -B -u dvs_gesture/final_eventprop/replay_validation.py "$VALIDATION_BACKUP"

The expected result is 1,045 correct predictions from 1,077
training-split recordings.

### Official test

The offline test reconstruction uses the six saved model readouts,
the frozen prediction archive and the recorded evaluation labels.

The independent reconstruction reproduced all 264 predictions
and all 14 incorrect recording identities.

The maximum absolute difference between reconstructed and frozen
class scores was zero in the verified offline run.

The reconstruction verifies score fusion and metric calculation.
It does not repeat GPU inference or training.

Set `EVAL_RUN` to the directory containing the six model archives,
`frozen_predictions.json` and `official_metrics.json`.

The following NumPy example reconstructs the selected ensemble
without importing the project evaluation functions.

    python -I -B - "$EVAL_RUN" <<'REPLAY'
    import hashlib
    import json
    import sys
    from pathlib import Path
    import numpy as np

    root = Path(sys.argv[1])

    def checked(name, expected):
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(name)
        return json.loads(data)

    frozen = checked(
        "frozen_predictions.json",
        "7f2bef66087e7571e2697744cc2af9d62e194594ef2956a7506072e32b04f0a1"
    )

    report = checked(
        "official_metrics.json",
        "f616403e3572a04f4210aaf93f6da50adacce14fecee37ec4264534fe847674d"
    )

    ids = frozen["recording_ids"]

    assert len(ids) == len(set(ids)) == 264
    assert report["recording_ids"] == ids

    def unit(x):
        x = x - x.mean(axis=1, keepdims=True)
        return x / np.maximum(
            np.sqrt((x*x).sum(axis=1, keepdims=True)),
            1e-12
        )

    branches = {}

    for branch in ("regup", "spatial", "temporal"):
        seeds = []
        for seed in (1, 2):
            name = f"{branch}_seed{seed}"
            path = root / (name + ".npz")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen["readout_sha256"][name]
            with np.load(path, allow_pickle=False) as z:
                assert z["recording_ids"].tolist() == ids
                assert z["checkpoint"].item() == 99
                assert z["branch"].item() == branch
                assert z["seed"].item() == seed
                assert z["experiment_id"].item() == frozen["experiment_identity"]
                x = z["logits"].astype(np.float64)
                offsets = z["offsets"].tolist()
                if branch == "regup":
                    assert offsets == [[i, j] for i in (-2, 0, 2) for j in (-2, 0, 2)]
                    x = np.average(x, axis=0, weights=[1,2,1,2,4,2,1,2,1])
                else:
                    assert offsets == [[0, 0]]
                    x = x[0]
                seeds.append(x)
        branches[branch] = unit(np.mean(seeds, axis=0))

    scores = unit(branches["regup"] + branches["spatial"])
    scores += branches["temporal"]

    pred = scores.argmax(axis=1)
    y = np.asarray(report["true_labels"])

    np.testing.assert_allclose(
        scores, frozen["scores"], atol=1e-12, rtol=0
    )

    np.testing.assert_array_equal(pred, frozen["predictions"])
    np.testing.assert_array_equal(pred, report["predicted_labels"])

    matrix = np.bincount(
        11*y + pred, minlength=121
    ).reshape(11, 11)

    np.testing.assert_array_equal(
        matrix, report["metrics"]["confusion_matrix"]
    )

    correct = int(np.trace(matrix))
    assert correct == 250

    print("Correct:", correct)
    print("Errors:", len(y) - correct)
    print("Accuracy: %.8f%%" % (100 * correct / len(y)))
    print("OFFLINE REPRODUCTION PASS")
    REPLAY

## 15. Experiment provenance

| Experiment | Git commit |
|---|---|
| Final training | `e4125cbcc6d068eecc38f89482ecf11e6699780a` |
| GPU inference verification | `7a05fa77d1f744415d804fd6c5a6202c0423aa68` |
| Official evaluation | `d72a709c7203d43cb990fb1965613a494bd9d32f` |

| Slurm operation | Job ID |
|---|---:|
| Final training | 12655519 |
| Final training verification | 12655811 |
| Inference probe | 12661665 |
| Test encoding | 12662322 |
| Test inference | 12662323 |
| Prediction freezing | 12662324 |
| Official scoring | 12662334 |

### Archived SHA256 digests

| Artifact | SHA256 |
|---|---|
| Model selection | `256dc57a2ca2a95c5c360ea09530eace4ab19aa9553f5e7a6903eaead40187d9` |
| Final weight manifest | `c6d4420a05f44081d443c68effae0c7a5ec74e5ef7262b65cac00f15c2b4ae19` |
| Test input archive | `f8d490ef72aa55fbe5a9e0b2fa9b1067b07bb2fa0e05d5da4fa7622ae4f070dc` |
| Frozen predictions | `7f2bef66087e7571e2697744cc2af9d62e194594ef2956a7506072e32b04f0a1` |
| Official metrics | `f616403e3572a04f4210aaf93f6da50adacce14fecee37ec4264534fe847674d` |

The original training documentation and `selection.json` preserve
the state of the experiment before official test evaluation.

The archived training inputs, model weights and prediction files
are external experiment artifacts. Replaying the exact reported
results requires access to these artifacts.

## 16. Interpretation and limitations

The validation result was obtained during model development and
ensemble selection. The official test result is reported separately.

The measured official accuracy is 94.6970%, corresponding to
250 correct classifications from 264 recordings.

The test split contains six subjects. Performance across subjects
ranges from 87.27% to 100%.

The final method uses multiple trained networks, translated
inference views and fixed feature extraction. Comparisons with
single-network methods should account for these differences.

No energy consumption or end-to-end deployment latency measurements
are claimed for this experiment.

The archived experiment is retained as the reference result
for subsequent reproducibility studies.
