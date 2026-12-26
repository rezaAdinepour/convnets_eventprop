# DVS Gesture with mirror test-time augmentation

The archived validation experiment classified **1,024 of 1,077 recordings
correctly (95.0789%)**. Each of the 23 training subjects belonged to one
validation fold. The official test recordings were excluded. These folds were
also used during development, so the figure describes validation performance.

| Validation method | Correct out of 1,077 |
| --- | ---: |
| Frozen spatial ensemble B | 1,003 |
| Two mirror-trained seeds with TTA, without B | 1,002 |
| B and duplicate-trained control with TTA | 1,012 |
| B and mirror-trained models on the original view | 1,022 |
| B and mirror-trained models with TTA | **1,024** |
| Same combination with repeated predictions | **1,024** |

Mirror TTA corrected three decisions and lost one compared with the original
view. The table reports the pooled accuracy across recordings. Each fold
contributes in proportion to its size.

| Held-out subjects | Recordings | Original view with B | Mirror TTA with B |
| --- | ---: | ---: | ---: |
| 01–03 | 153 | 150 | 150 |
| 04–06 | 154 | 142 | 142 |
| 07–09 | 143 | 141 | 141 |
| 10–12 | 99 | 84 | 85 |
| 13–15 | 154 | 144 | 145 |
| 16–18 | 143 | 137 | 137 |
| 19–20 | 88 | 88 | 88 |
| 21–23 | 143 | 136 | 136 |

## Inspect an archived inference run

Run these commands from `dvs_gesture/`. Use the path to a directory containing
`reference.npz`, 32 prediction archives and their matching `.done` markers.
Reading the report only needs Python and NumPy. It does not load any model,
submit a job or write to the archive.

```bash
python -B mirror_tta/tta.py status /path/to/archived_inference
```

Check the number of completed predictions, the original-view baseline, the
class changes on repeat and the final summary. Small floating-point changes
in logits are possible even when all predicted classes agree.

## Diagnose the 53 validation errors

The independent inference run from revision `2794b71` reproduced the archived
predicted classes on all 1,077 recordings, including the same 53 errors. Both
runs used the same trained weights and frozen reference scores. Logits varied
slightly across runs. This verifies inference with those artifacts. Training
from scratch and generalization to the official test set remain separate checks.

Run the following from `dvs_gesture/` on a CPU node using the project environment.
The first directory supplies the diagnostic scores. The second is optional and
checks alignment and stability. Omit `--details` to suppress recording paths.

```bash
python -B mirror_tta/analyze_errors.py /path/to/new_inference \
    --compare /path/to/archived_inference --expect-correct 1024 --details
```

The report reads only the reference and the 16 mirror models used for the
final score. It checks the original and repeated predictions, then groups
errors by branch decisions, true class rank, confusion pair, subject, gesture
and recording condition. `ScoreGap` is the difference between the highest
score and the true-class score. Folder names supply the condition labels.

For spatial scores B and normalized temporal scores T, consider
`(1-w) B + w T` with `0 <= w <= 1`. Each competing class gives a linear
constraint on w for the true class to come first. A recording is marked
`Blocked` if the constraints have no common solution on every checked pass,
even allowing ties and a tolerance of 1e-12. A nonempty interval only
establishes the possibility of tying or winning for that recording.

The maximum number of overlapping intervals bounds how many recordings
could be correct with **one shared weight**. The pass order is first run,
its repeat, comparison run and its repeat. These are optimistic bounds from
validation labels. The tool does not choose a weight or change the model.

## Reproduce inference on Artemis

Use a clean checkout and the existing [Artemis environment](../slurm/README.md).
Set `CV` to a completed training experiment, separate from this repository.
It needs the private files below.

- `inputs/mirror_inputs.npz`, `inputs/mirror_permutation.npy` and eight
  `inputs/reference_<fold>.npz` files with aligned labels, paths, subjects
  and the frozen out-of-fold scores B, A and F.
- One `<arm>_<fold>_seed<seed>/` folder per run, with `COMPLETE`, `config.json`,
  `encoding.npz`, `reload.npz`, `checkpoints/99-conv1-weight.npy` and
  `checkpoints/99-output-weight.npy`. A partial backup without training
  completion markers can still be used to inspect archived predictions.

```bash
CV=/path/to/completed_mirror_cv
bash -l mirror_tta/submit.sh infer "$CV"
```

The launcher copies source files to a fresh experiment directory, records
the Git revision, links the input run and checks the package versions,
input permutation, fold alignment, checkpoint shapes and archived scores on
a CPU node. It requires the original 1,022-correct baseline. The manifest
protects the inputs and code between preflight and execution. One task per
fold handles four models, with at most four concurrent GPUs. Each model
receives original, mirrored, mirrored and original views in that order.
Training and inference builds use node-local temporary directories. The
submission prints a `bash -l .../status.sh` command for the new directory.

## Train the temporal arms

Use the same `CV` folder for the ten prepared input files. Training starts
from new weights. It never loads the old checkpoints. Each of the 32 tasks
archives all 100 epochs, verifies the reloaded predictions and marks successful
completion. The new run has a different location from its input.

```bash
bash -l mirror_tta/submit.sh train "$CV"
```

After all training tasks succeed, pass the new folder to the inference
launcher. This mode keeps B and F fixed and measures the new original-view
baseline without requiring a new training run to match every archived score.

```bash
bash -l mirror_tta/submit.sh infer-retrained /path/to/new_training_run
```

If the mirror inputs need to be recovered from an ordered temporal archive,
run the following in the project environment on a CPU node. The destination
must be new. The eight reference files come from the prior validation ensemble.

```bash
python -B mirror_tta/prepare_inputs.py /path/to/temporal_counts.npz "$CV/inputs" /path/to/new_cv_inputs
```

The source repository alone cannot recreate the archived score. The ordered
count archive and prior out-of-fold reference scores are separate research
artifacts. This workflow starts at those artifacts or the prepared mirror inputs.
It does not rebuild all preceding experiments from raw recordings.

## Method and provenance

- [prepare_inputs.py](prepare_inputs.py) uses the archived integer counts for
  the three lags of 20, 80 and 160 ms. Reflection permutes 2,896 directed pair
  features within each lag and sign block. The spatial prefix is zeroed. The
  inverse label permutation is `[0,2,1,6,5,4,3,7,8,9,10]`.
- [train_mirror.py](train_mirror.py) adds a second copy of each training example,
  reflected with a mapped label for the mirror arm and unchanged for the control.
  Validation uses the untouched subjects. The encoding seed is 1 and the training
  seeds are 1 and 2. The network uses a 4×4×2,368 input, 3×3 convolution with
  16 LIF filters and 11 readouts over 128 timesteps. The spike window is 96,
  the batch size is 32 and the learning rate is 0.001.
- [mirror_worker.py](mirror_worker.py) is the original training worker, preserved
  byte for byte for hash verification. Use the launcher to supply its data and
  layout. Its historical standalone entry point predates the mirror experiment.
  [model.py](../model.py) compiles training with mlGeNN's EventPropCompiler.
  The final weights are from epoch 100 (zero-based checkpoint 99).
- [tta.py](tta.py) centers each score vector over classes and divides it by
  its L2 norm (`unit`). B combines normalized Grid2 and full spatial co-activity
  scores and is normalized again. For each mirror-trained seed, average original
  logits and inverse-mapped reflected logits. Average the two seeds, apply
  `unit`, add B and take the class with the highest score. The duplicate arm
  and the alternative A and F combinations are reported separately.

The historical result used mlGeNN 3.0.0, PyGeNN 5.5.0 and NumPy 2.5.5.
The [archived protocol](reference_protocol.json) records the worker and model
hashes. The original inference script had SHA-256
`81791827e487a9f899f6c418ab4e7b267cfed586816fb685a9363fa7191c2d5c`.
This checkout adapts the paths, preflight and launchers for new snapshots.
The numbers above come from the archived run and its independent inference
check on Artemis.
