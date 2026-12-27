# DVS Gesture classification with EventProp

This directory contains the selected convolutional spiking neural
network ensemble for DVS Gesture classification using GeNN and
mlGeNN with EventProp learning.

The workflow separates model development, subject-independent
validation, final training and held-out evaluation.

## 1. Selected validation result

The selected ensemble is identified as `B_center_scale` in
`selection.json`.

| Metric | Value |
|---|---:|
| Dataset | DVS Gesture |
| Classes | 11 |
| Training subjects | 23 |
| Unique training recordings | 1,077 |
| Subject-independent validation folds | 8 |
| Training seeds | 1 and 2 |
| Models per validation fold | 6 |
| Selected validation models | 48 |
| Correct predictions | 1,045 |
| Incorrect predictions | 32 |
| Validation accuracy | 97.02878366% |
| Official test accuracy | Pending |

The reported accuracy was obtained during model development using
eight subject-separated validation folds from the official training
split. Model development and ensemble selection used these folds.

The official test split was excluded from this validation protocol.

The archived prediction sequence has SHA256 digest
`87b67de2593caf79ea6595fc4244fe4026031dc779a585fa9ebd453c44a80e43`.

### Validation results by subject group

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
| Total | 1,077 | 1,045 |

### Component results

| Component | Correct | Validation accuracy |
|---|---:|---:|
| Regup Grid2 | 977 | 90.714949% |
| Spatial ensemble B | 1,003 | 93.129062% |
| Center Scale | 1,035 | 96.100279% |
| B + Center Scale | 1,045 | 97.028784% |

## 2. Learning method

All three branches use the mlGeNN `EventPropCompiler` through
`networks.py` and the shared implementation in `../model.py`.

Training uses sparse categorical cross-entropy, Adam optimisation,
exponential synapses and an 11-class leaky-integrator readout.

The selected ensemble uses EventProp-trained spiking networks.
The final score fusion contains no fitted ridge classifier.

## 3. Input preprocessing

The three branches share the same underlying event recordings.

| Setting | Value |
|---|---|
| Encoding | EvDownsampling |
| Crop duration | 4,000 ms |
| EvDownsampling parameters | 420.0, 16.0, 1.2 |
| Simulation time bin | 1 ms |
| Encoded input shape | 34 x 34 x 2 |
| Unique training recordings | 1,077 |
| Encoded training spikes | 68,566,143 |

The preprocessing implementation verifies recording identities,
subject assignments, event counts and the selected encoder settings.

The eight historical validation caches provide disjoint subsets of
the official training data. Final training combines these subsets
into a single training set.

## 4. Network architectures

### Regup

Regup processes the encoded event stream directly.

- Input shape of 34 x 34 x 2
- Three convolutional stages with 24, 24 and 16 channels
- Hidden population of 512 neurons
- Eleven output neurons
- 89,200 trainable weights
- 3,999 simulation timesteps
- Batch size of 16
- Peak learning rate of 0.012
- Five-epoch warmup and cosine decay
- Spatial shift, zoom and rotation augmentation
- Weighted nine-view Grid2 inference

### Spatial

The Spatial branch processes multiscale spatial co-activity
features encoded as spikes.

- Input shape of 4 x 4 x 3,152
- Sixteen convolutional filters
- Eleven output neurons
- 456,704 trainable weights
- 128 simulation timesteps
- 96-step input window
- Batch size of 32
- Constant learning rate of 0.001

### Temporal

The Temporal branch processes motion features with spatial
centering and scale normalisation.

- Input shape of 4 x 4 x 2,368
- Sixteen convolutional filters
- Eleven output neurons
- 343,808 trainable weights
- Temporal bins of 20 ms
- Temporal lags of 20, 80 and 160 ms
- 128 simulation timesteps
- 96-step input window
- Batch size of 32
- Constant learning rate of 0.001
- Mirror augmentation with class remapping during training
- Original-view inference

Mirror augmentation increases the temporal training set from
1,077 unique recordings to 2,154 training examples.

## 5. Ensemble fusion

Each branch is trained independently with seeds 1 and 2.

Let `unit` subtract the mean class score from each recording
and normalise the resulting vector by its L2 norm.

The selected fusion rule is implemented in `fusion.py`.

    R = unit(mean_regup_grid2)
    S = unit(mean_spatial_full)
    T = unit(mean_center_scale_original)

    B = unit(R + S)

    final_scores = B + T
    prediction = argmax(final_scores)

The branch means are calculated across the two training seeds.

Regup Grid2 averages nine translated views with separable
weights of 1, 2 and 1 along each spatial axis.

Fusion checks the identity and ordering of every recording
before combining class scores.

## 6. Temporal input reproducibility

The temporal feature extractor quantises floating-point features
into integer spike counts.

A cross-CPU reproducibility check identified a rounding-boundary
difference affecting one feature value in the training inputs.

`training_reference.py` verifies the frozen temporal training
archive and checks the recomputed features against its integer
counts.

The allowed discrepancy is limited to one feature value across
the entire training set, with a difference of exactly one spike
and a distance of at most 1e-7 from the rounding boundary.

The checks also cover recording identities, labels, subjects,
fold assignments, encoding phase, input layout and reflection.

The verified archive has SHA256 digest
`47a462252731956937dc1e10b9ed147dc160350688d57f47d556b5b926e8271c`.

This archive is specific to the official training recordings.
Features for previously unseen recordings must be computed
independently.

## 7. Final training protocol

The final training workflow creates six independently initialised
models using all 1,077 official training recordings.

| Slurm task | Branch | Seed | Examples | Batch | Batches per epoch |
|---:|---|---:|---:|---:|---:|
| 0 | Regup | 1 | 1,077 | 16 | 68 |
| 1 | Regup | 2 | 1,077 | 16 | 68 |
| 2 | Temporal | 1 | 2,154 | 32 | 68 |
| 3 | Temporal | 2 | 2,154 | 32 | 68 |
| 4 | Spatial | 1 | 1,077 | 32 | 34 |
| 5 | Spatial | 2 | 1,077 | 32 | 34 |

| Setting | Value |
|---|---:|
| Training epochs per model | 100 |
| Total training epochs | 600 |
| Total training batches | 34,000 |
| Total trainable weights | 1,779,424 |
| Fixed encoding seed | 1 |
| Final checkpoint index | 99 |

Checkpoint index 99 was fixed during model development.

The training workflow uses a probe of 32 training recordings to
verify checkpoint reload consistency. Probe results measure
reproducibility and provide no independent accuracy estimate.

## 8. Software environment

The verified Artemis training environment uses the following
software versions.

| Software | Version |
|---|---|
| Python | 3.12.3 |
| mlGeNN | 3.0.0 |
| PyGeNN | 5.5.0 |
| NumPy | 2.5.5 |
| Tonic | 1.5.0 |
| CUDA | 12.4.0 |

The existing Artemis environment is loaded through
`../slurm/env.sh`.

The project uses the existing GeNN and mlGeNN installations.

## 9. Source files

| File | Purpose |
|---|---|
| `selection.json` | Frozen model selection and validation protocol |
| `replay_validation.py` | Archived validation reconstruction |
| `fusion.py` | Recording-level score fusion |
| `check_fusion.py` | Independent fusion verification |
| `preprocessing.py` | Shared training input handling |
| `check_preprocessing.py` | Recording and spike verification |
| `features.py` | Spatial and temporal representations |
| `check_features.py` | Feature reconstruction checks |
| `networks.py` | Network construction and compiler settings |
| `check_networks.py` | Architecture and checkpoint compatibility |
| `training_reference.py` | Temporal integer input verification |
| `train_final.py` | Training and checkpoint reload checks |
| `smoke.sh` | Two-epoch Artemis smoke workflow |
| `full_runs.py` | Six-model training controller and verification |
| `full.sh` | Slurm submission, monitoring and verification |

## 10. Offline validation reproduction

Run the commands from the repository root using the project
Python environment.

Set `BACKUP` to the directory containing the archived
`SHA256SUMS` manifest and `files` directory.

    python -I -B -u dvs_gesture/final_eventprop/replay_validation.py "$BACKUP"

The replay verifies 1,024 archived files, 48 selected models,
144 selected checkpoint weight files and all 32 error identities.

It reconstructs the validation result from archived predictions
without training or GPU inference.

## 11. Local training plan verification

From the repository root, select the existing project interpreter.

    export DVS_PLAN_PYTHON="$(command -v python)"
    bash dvs_gesture/final_eventprop/full.sh plan

Expected completion messages include

    ALL SIX CONFIGURATIONS PASS
    LOCAL WORKFLOW PLAN PASS

This mode checks the configuration without submitting Slurm jobs.

## 12. Artemis execution

### Prerequisites

The workflow requires a clean checkout of
`feat/dvs-gesture-eventprop-final` synchronised with its upstream
branch.

The existing Artemis workspace must contain the training data,
the eight verified encoding caches, the EventProp virtual
environment and a successful smoke experiment.

The successful smoke experiment must include its frozen source
manifest, verified temporal training archive and successful
completion markers for all three branches.

### Submit final training

Set `SMOKE` to the absolute path of the verified smoke experiment.

From the Artemis repository root, run

    bash -l dvs_gesture/final_eventprop/full.sh submit "$SMOKE"

The launcher verifies the previous smoke results and creates a
new independent experiment directory.

It archives the committed project sources, copies the verified
training archive, checks source compatibility and runs a CPU
preflight before GPU submission.

### Slurm resources

| Resource | Request |
|---|---|
| Partition | gpu |
| GPU per task | 1 |
| CPUs per task | 4 |
| Memory per task | 40 GiB |
| Wall time per task | 2 hours |
| Job array | 0-5%4 |
| Maximum simultaneous GPUs | 4 |

GeNN compilation uses a unique temporary directory under
node-local `/tmp`.

Training outputs are stored in the experiment directory.

### Monitor training

Set `RUN` to the absolute experiment directory printed by the
submission command.

    bash "$RUN/dvs_gesture/final_eventprop/full.sh" status

The status command reports Slurm accounting, completed epochs,
the latest training metrics and model verification markers.

### Verify completed training

When all six models have completed, run

    bash -l "$RUN/dvs_gesture/final_eventprop/full.sh" verify

The expected final message is

    ALL SIX FINAL EVENTPROP MODELS VERIFIED

## 13. Training outputs

Each model directory contains the following artefacts.

| Artefact | Contents |
|---|---|
| `config.json` | Configuration, software versions and source identity |
| `training_manifest.npz` | Recording identities and sample mapping |
| `metrics.jsonl` | Per-epoch training metrics and learning rates |
| `checkpoints/` | Initial and intermediate weight files |
| `reload.npz` | Original and reloaded probe predictions |
| `reload.json` | Reload checks and layer weight changes |
| `COMPLETE` | Training and reload completion marker |
| `FINAL_VERIFIED` | Controller verification marker |

Temporal models also produce `temporal_reference.json`.

Checkpoints are saved at initialisation, after epochs 1 and 2,
and after every tenth epoch through epoch 100.

Final verification checks the full training history, the
configured learning rates, finite weight values, changes in
every trainable layer and agreement of checkpoint reload
predictions on the training probe.

## 14. Held-out evaluation policy

The official test split remains reserved for the final evaluation.

Before evaluation, preserve the six trained models, verify the
selected checkpoint index for every branch and record the source
commit and model checksums.

Use the frozen preprocessing, representations, inference views
and score fusion rule.

Report official test accuracy separately from the development
validation result. Keep model selection independent of the
official test labels.
