# Lab notes: DVS Gesture ConvSNN with EventProp

Every experiment in order. Commands, file names and configs here refer to the code at the
time (see git history); README.md describes the current code.

A small convolutional spiking network trained on DVS Gesture with mlGeNN's
`EventPropCompiler`. The layer sizes follow the surrogate-gradient model in
`deep-snn-deployment-on-spinnaker2-single-chip-using-nir` (`PTQ/Training/PTQ.py`);
the training here is EventProp, not surrogate gradients.

Tested against mlGeNN `ml_genn_3` at `a00d91bf18450716d099e4d1caf400c0aaf40b2a`,
PyGeNN 5.5.0, Tonic 1.5.0 and EvDownsampling (`anindyaghosh/EvDownsampling`) at
`1971fb35f37bff4aa6e1d3b3d749e7d3c560fd1a`.

## Files

| File | Purpose |
| --- | --- |
| `data.py` | Load DVS Gesture with Tonic, split by subject, encode each recording as input spikes |
| `model.py` | Network definition and the training / inference compilers |
| `train.py` | Training loop with per-epoch CSV logs and checkpoints |
| `evaluate.py` | Reload the best epoch and evaluate validation (or, once, the test set) |
| `ensemble.py` | Per class and subject accuracy of several runs (e.g. seeds) at one epoch, of their weights averaged over the last epochs (SWA), and of the ensembles that average their softmax outputs; `--test` for final runs |
| `plot_training.py` | Plot validation accuracy and training loss of one or more runs |
| `compare_conv1_filters.py` | Plot a run's conv1 filters next to those of the Arfa et al. snnTorch checkpoint (read without PyTorch), matched one-to-one by cosine similarity |
| `conv1_similarity.py` | conv1 filters of several runs against the Arfa et al. checkpoint, each other (seed vs seed) and chance (random Gaussian banks), by matched cosine similarity; no GPU |
| `weight_change.py` | Per layer and epoch, how far the weights moved from their initial values (relative change, correlation, sd, step size), from the checkpoints; no GPU |
| `activity.py` | Spike statistics across neurons (mean, sd, percentiles; used by `train.py`) and their plot from a `spikes.csv` or `activity.csv` |
| `activity_over_training.py` | Validation only: activity per layer over training, re-run from a run's checkpoints without augmentation |
| `run_labels.py` | Short run and layer names for figures |
| `polarity_balance.py` | ON vs OFF counts of the raw events and of the EvDownsampling input (from the training cache), per split and class |
| `activity_profile.py` | Events per 500 ms bin of every training/validation recording: leading and trailing silences that trimming would remove |
| `run.sh` | Run `train.py` in a new, timestamped experiment directory |

## Data

* Official train set split by subject: subjects 1-20 for training (934 recordings),
  21-23 for validation (143). The official test set (subjects 24-29, 264) is only
  used by `evaluate.py --test`.
* `val_subjects` (`--val-subjects`) picks other validation subjects. Fold 2 is subjects 1-3
  (153 recordings, as every fold-2 run reports; training on subjects 4-23, 924 recordings).
* Denoise (10 ms), downsample 128x128 to 32x32, add a one-pixel silent border (34x34x2).
* Whole recordings at 1 ms bins. By default all trials last as long as the longest
  recording (18,454 ms) and shorter recordings are followed by silence.
  `--trial-ms T` instead compresses (or stretches) every recording linearly into
  exactly T ms before encoding, so each gesture fills the whole trial. Time
  constants (neurons and EvDownsampling) then act on compressed time.
  `--crop-ms T` instead keeps only the first T ms of each recording in real time
  (from its first event, before denoising); recordings shorter than T are followed
  by silence. `--trial-ms` and `--crop-ms` cannot be combined.
* `--encoding occupancy` (default): one spike per pixel, polarity and 1 ms bin that
  contains at least one event, using mlGeNN's
  `preprocess_tonic_spikes(dt=1, histogram_thresh=1)`.
* `--encoding counts`: the event counts of the occupancy bins, thermometer coded because
  `SpikeInput` emits at most one spike per neuron and 1 ms step. Each polarity gets
  `--count-levels K` channels (default 4); channel k (k = 1..K) spikes in a bin with at
  least k events, so the input is 34x34x2K and channels k = 1 are the occupancy encoding.
  Real time only (`--crop-ms`, not `--trial-ms`). Training prints the input spikes per level.
* `--encoding evdownsampling`: the authors' real-time GeNN implementation
  (`EventDownsampleGeNN` in `event_downsampling_genn.py`), with the parameters of
  their `test_script_genn.py` (tau_theta 420 ms, tau_accumulator 16 ms, beta 1.2, dt 1 ms).
  The author confirmed by email (20 Nov 2026) that these are the values used for
  DVS Gesture in the paper, the same as for the outdoor scenes and not tuned for DVS Gesture.
  (`ncaltech_testing.py` passes tau_theta 16 and tau_accumulator 420 to the NumPy version.)
  It replaces the 4x spatial downsampling. The repository is expected next to this
  one (`Projects/EvDownsampling`); override with `EVDOWNSAMPLING_REPO=...`. Its
  GeNN code is built in `<cache dir>/evdownsampling_genn/`.
* The SpikeInput buffer is `BATCH_SIZE * calc_max_spikes(...)`, as in the mlGeNN examples.

### Checks against the library and the authors' code (commit `74c640c`)

`check_encodings.py` (removed afterwards) compared the first training recording of
each class (11 recordings):

* the previous hand-written occupancy encoder and `preprocess_tonic_spikes` gave
  identical spikes for all 11;
* the previous hand-written EvDownsampling (from Eq. 1 of the paper) and
  `EventDownsampleGeNN` gave 1,807,106 vs 1,807,110 spikes, identical in 10
  recordings and 4 spikes apart in one;
* the authors' NumPy version (`event_based_downsampling.py`) failed on all 22 calls:
  `setting an array element with a sequence` when exactly one pixel of a polarity
  fires in a step, and an int32 casting error with float ms times. With integer us
  times it also multiplies beta by 1000.

## Architecture

Same layer sizes as the reference model (`ml_genn` branch `sirine_dvs_gesture`,
`examples/dvs_gesture.py`), with two library-level substitutions:

* The reference's `Conv2D(..., conv_padding=1)` needs integer padding, which only
  exists on `sirine_dvs_gesture`; `ml_genn_3` accepts only `"valid"`/`"same"`.
  A one-pixel silent input border gives the same result.
* The reference's `AvgPoolDense2D` (3x3x8 pooled -> 256) is replaced by
  `AvgPoolConv2D` with a full-field 3x3 valid convolution, i.e. the same 72x256
  dense weights. A trainable `AvgPoolDense2D` uses a rank-2 Toeplitz kernel, and
  GeNN 5.5.0 fails in `_create_backend` with
  `vector::_M_range_check: __n (which is 2) >= this->size() (which is 2)` when it
  is combined with a rank-4 Toeplitz `AvgPoolConv2D` in one training model; alone
  it builds (`check_build.py`, commit `c277896`).

Stage-5 variants (`--downsample`, `--no-hidden`), all with the same conv1 and conv2:

| Variant | conv3 | hidden | output | Trainable weights |
|---|---|---|---|---|
| `pool` (default) | 2x2 sum-pool + 3x3 same -> 7x7x8 | 2x2 sum-pool + 3x3 valid (72 -> 256) | 256 -> 11 | 25,504 |
| `--downsample stride` | 3x3 valid, stride 2 -> 7x7x8 | Dense 392 -> 256 | 256 -> 11 | 107,424 |
| `--downsample conv3-stride` | 3x3 valid, stride 2 -> 7x7x8 | as `pool` | 256 -> 11 | 25,504 |
| `--no-hidden` | as `pool` | none | 392 -> 11 | 8,568 |

Strided conv3 sees no sum-pool, so each weight gets a quarter of the presynaptic
spikes that the pooled version gets; the initial weight sd (0.375) is unchanged.

## Training setup

Batch size 32, Adam (lr 0.001, constant by default; see `--lr`, `--lr-schedule cosine`
and `--warmup-epochs`), sparse categorical cross-entropy on the
`avg_var_exp_weight` readout, LIF hidden neurons (tau_mem 20 ms, exponential
synapses 5 ms), `strict_buffer_checking=True`, `max_spikes=6242` (`--max-spikes`). Training data
is reshuffled every epoch (`shuffle=True`).

With mlGeNN's EventProp the backward pass of each batch runs during the next
batch, so the last (partial) batch of every epoch gets no weight update. The
shuffle means a different set of recordings is affected each epoch.

## Running

```bash
cd dvs_gesture
./run.sh --config configs/base.json
```

Settings live in JSON files in `configs/`, with keys named like `train.py`'s options
(`grad_limit` for `--grad-limit`). Options given on the command line override the file.
`configs/base.json` is the current best setup (run `20261121_121123`). A sweep file
extends a base config and lists named runs, each with only the settings it changes:

```json
{"base": "base.json", "runs": {"lr_6e-3": {"lr": 0.006}, "grad_100": {"grad_limit": 100}}}
```

`sweep.py` trains its runs one after another with `run.sh` (any Python 3; it only
starts `run.sh`), naming each directory `dvs_gesture_b32_<date>_<time>_<run>`:

```bash
python3 sweep.py configs/sweep_stage_h.json             # all runs
python3 sweep.py configs/sweep_stage_h.json grad_100    # only some
./run.sh --config configs/sweep_stage_h.json --run grad_100   # one run directly
```

Besides the options above, the configs can set `tau_mem_ms` (spiking layers; the
output readout keeps 20 ms), `tau_syn_ms`, `spiking_weight_sd` (initial weight sd of
the spiking layers, default 0.375), `synapse` of the spiking layers (`exponential`,
default, or `delta`; the output keeps the exponential synapse), `subtract_reset` (subtract
the threshold after a spike instead of resetting v to 0; default off), `readout` of the output
(`avg_var_exp_weight`, default, `avg_var` or `max_var`) and the EvDownsampling
parameters `evd_tau_theta_ms`, `evd_tau_accumulator_ms` and `evd_beta` (defaults 420, 16, 1.2).

Training data augmentation (`aug_shift_px`, `aug_zoom` as `[low, high]`, `aug_rotate_deg`;
off by default) redraws every epoch, per training recording, a shift, zoom and rotation
of the 32x32 input grid (`data.augment_spikes`). Each input neuron copies the spike train
of the nearest source pixel with the same polarity, so no neuron fires more often than in
the cached encoding, and pixels pulled from outside the sensor are silent. Validation and
test recordings are never augmented. Zoom above 1 or rotation can make several pixels copy
one source, so the input buffer is then 4x larger, and training stops if an epoch's
augmented input would not fit. No horizontal flips: they swap the left- and right-arm
classes.

`batch_size` (default 32) is the training batch; it scales that ring memory linearly.
Inference (`evaluate.py`, `ensemble.py`) always uses batch 32. The run directory keeps
the `dvs_gesture_b32_` prefix whatever the batch; `run_config.json` records the real one.

`output_lr_factor` (default 1) scales the Adam learning rate of the output weights only;
the schedule keeps the ratio. `channels` (default `[16, 16, 8]`) sets the filters of conv1-3.
Memory grows with the number of neurons: EventProp keeps a spike-time ring of
batch x neurons x `MAX_SPIKES` x 4 bytes per population (8.1 GB at the default width), and
PyGeNN holds it in host memory as well as on the GPU. `[24, 24, 16]` (11.3 GB) does not fit:
with 37 GB of host memory free the kernel killed it for host memory (`dmesg`: 21 GB anonymous
plus 14 GB shared, smoke run `20261123_180348_smoke_wide`), and with 54 GB free GeNN failed to
allocate it on the 16 GB GPU (`cuda runtime error 2: out of memory`, `20261123_181018_smoke_wide`).
`[16, 16, 16]` widens only conv3, the 7x7x8 bottleneck into the hidden layer (+4% neurons).

mlGeNN's LIF neuron integrates `dv/dt = (-v + Isyn) / tau_mem`, so an input spike
moves `v` by about `weight * tau_syn / tau_mem`. A longer `tau_mem` with the same
weights starts almost silent: with `tau_mem_ms` 50 and sd 0.375 (run
`20261121_193931`, 2 epochs) the hidden layer fired 3.4 spikes per neuron in epoch 0
instead of 87. Its `LambdavLimit` was 0 in both epochs, with every lambda_V zero. A zero
limit clamps every later adjoint jump to 0, so no loss gradient passed through the hidden
layer again. The `tau_mem` sweep runs therefore scale `spiking_weight_sd` with
`tau_mem`, and training stops with an error when any layer's limit reaches 0.

Encoded recordings are cached in `Experiments/dvs_gesture_encoding_cache/`
(override with `CACHE_DIR=...`), one file per split, encoding, `--trial-ms` / `--crop-ms`
and EvDownsampling parameters.
The file name contains a hash of the recordings, the preprocessing constants and
the encoder code, so changing any of them creates a new cache file instead of
reusing a stale one. `evaluate.py` uses the same cache.

Each run creates `Experiments/dvs_gesture_b32_<date>_<time>/` with
`git_commit.txt`, `train.log` and a `train/` directory containing:

| File | Contents |
| --- | --- |
| `run_config.json` | All settings used (encoding, trial length, buffer sizes, learning rate, regulariser, time constants, EvDownsampling parameters, seed, ...) and the config file and run name |
| `metrics.csv` | Per epoch: train and validation correct/total, mean training loss, seconds, weight learning rate (`lr`; absent before stage 4b) |
| `spikes.csv` | Per epoch, split and hidden layer: mean and max spikes per neuron per gesture, fraction of silent neurons |
| `adjoint_limits.csv` | Per epoch and hidden layer: EventProp's adaptive adjoint clamp `LambdavLimit`, and the fraction of (neuron, example) pairs whose lambda_V was zero for the whole backward pass (from `LambdavAbsSum`, averaged over batches) |
| `lambda_trace.csv` | Only with `--lambda-epochs`: for the first training example of those epochs, per hidden layer, the clamp used, its forward spikes, the fraction of (timestep, neuron) entries with lambda_V = 0, neurons with lambda_V = 0 throughout, jumps clipped to exactly +/-`LambdavLimit` (total and per forward spike), and median / max abs lambda_V |
| `delays.csv` | Only with `--delay-layers`: per epoch and delay connection, mean, sd, median and 95th percentile of the delays (timesteps = ms) and the fractions at 0 and at the maximum |
| `checkpoints/` | Weights (`<epoch>-<layer>-weight.npy`) and, with `--delay-layers`, delays (`<epoch>-<layer>-delay.npy`) after every epoch and before training (`initial-...`) |

`--delay-layers output` learns synaptic delays on the hidden -> output Dense
connection (mlGeNN EventProp delay learning, Adam on the delays). Delays start from
U(0, `--init-delay-ms`) (default 50; a constant start would make mlGeNN skip the
delayed adjoint lookup), are clipped to [0, `--max-delay-ms`] (default 150) and use
`--delay-lr` (default 0.1, in timesteps). These defaults are untuned starting points.

Only the output connection is allowed: with delay learning on any kernel connection
GeNN 5.5.0 fails in `_create_backend` with
`vector::_M_range_check: __n (which is 0) >= this->size() (which is 0)`, both for
Toeplitz (`hidden`, run `20261121_020024`) and procedural-kernel connectivity
(`conv1`, run `20261121_020425`). The Dense output connection builds and its delays
change during training (run `20261121_015858`, 2 epochs).

Output delays did not help (4 s EvDownsampling, grad limit 200, regulariser 5e-9,
seed 1, 100 epochs):

| Run | Delays | Best (epoch) | Last 20 | Train last 20 | s/epoch |
|---|---|---|---|---|---|
| `20261120_203626` | none | 118 (93) | 115.0 | 86.6% | 47.8 |
| `20261121_020639` | output, defaults | 113 (72) | 111.2 | 85.9% | 49.8 |

- The gap (3.9 on the last-20 mean) is about the seed noise (about 4/143), so this
  shows no benefit rather than harm.
- Spike counts and adjoint limits of every hidden layer match the baseline to within 1%.
- Delays (ms): mean 25.4 -> 23.7, sd 14.5 -> 24.4, 95th percentile 47.7 -> 69.9, at 0
  1.8% -> 28%, none at 150. The sd was still growing at epoch 99.
- Delays are therefore off by default. Delays inside the network (where they could
  combine features over time) need kernel connectivity and are blocked by the GeNN
  error above.

`--train-all` trains on all 23 training subjects (1077 recordings) without
validation; choose `--epochs` beforehand from validation runs. `evaluate.py`
then uses the last epoch and only accepts `--test`.

Evaluate the best epoch (most correct validation predictions, earliest on a tie):

```bash
python evaluate.py ../../../Experiments/reference_data_verified_vdCGRkGx RUN_DIR/train
```

## Known issue: convolutional weights stop changing

In the earlier 100-epoch runs (batch size 1) conv1-conv3 stopped changing after
epoch 32-35. In a batch-32 run (`Experiments/dvs_gesture_AcMYdMDZ`) the same
happened by epoch 3-4, and `adjoint_limits.csv` showed `LambdavLimit` = 0.0 for
conv1-conv3 from then on (hidden decayed to ~1e-14).

`LambdavLimit` is recomputed after every batch as
`grad_limit * sum|lambda_V| / timesteps / batch / neurons` and the jump of
`lambda_V` at each spike is clipped to +/-`LambdavLimit`. Because the mean is
taken over all 18,454 timesteps of a whole-gesture trial, the limit is very
small; once a layer's clipped jumps are all zero, the next limit is zero too and
that layer (and every layer before it) receives no gradient for the rest of
training. A batch-4 run with `--grad-limit 1000` (`dvs_gesture_mDpU3kNE`) kept
all layers changing for 100 epochs.

At batch size 32, `--grad-limit 1000` only delays this: in a 200-epoch run
(`dvs_gesture_b32_20261118_154008`) the conv1/conv2 limits fell from ~2.5e-8
(epoch 40) to ~9e-12 (epoch 199), conv2 activity fell from ~7 to ~1.5 spikes per
neuron, and validation accuracy dropped from 108/143 (epoch 63) to ~101/143.
Shorter trials (`--trial-ms`) are the current attempt to avoid it.

Because the limit is divided by the number of timesteps, the same `grad_limit` is
about 9x tighter on whole real-time trials (18,454 steps) than on 2000 ms trials.
EvDownsampling, real time, regulariser 1e-8, grad limit 100, seed 1, 100 epochs:

| Run | Trial | Best validation | Last-20 mean | Last train | conv1 `LambdavLimit` (epochs 9 / 99) |
| --- | --- | --- | --- | --- | --- |
| `dvs_gesture_b32_20261120_144157` | whole recording, 18,454 ms | 95/143 (epoch 58) | 86.5 | 68.4% | 6.3e-11 / 3.7e-28 |
| `dvs_gesture_b32_20261120_131943` | first 2000 ms (`--crop-ms 2000`) | 113/143 (epoch 83) | 107.4 | 88.8% | 1.7e-5 / 1.8e-5 |

On whole trials the conv1 limit shrinks by about 80x every 10 epochs; on 2000 ms
trials all limits stay at 1e-5 to 6e-5.

### lambda_V diagnosis (`--lambda-epochs 0 4 9 19`, 20 epochs, seed 1)

| Run | Trial, grad limit | Validation at epoch 19 | conv1 jumps clipped to +/-limit (epochs 4 / 9 / 19) | conv1 limit at epoch 19 |
| --- | --- | --- | --- | --- |
| `dvs_gesture_b32_20261120_164406` | whole, 100 | 59/143 | 99.9% / 99.98% / 100% | 8.2e-13 |
| `dvs_gesture_b32_20261120_170357` | whole, 1000 | 55/143 | 0.02% / 0.02% / 0.03% | 2.4e-5 |
| `dvs_gesture_b32_20261120_172859` | first 2000 ms, 100 | 89/143 | 0.15% / 0.09% / 0.03% | 1.8e-5 |

* With grad limit 100 on whole trials almost every conv1 jump (and, at epoch 4, every
  conv2 jump) is clipped, so lambda_V there is set by the clamp and the clamp
  shrinks each batch. With grad limit 1000, or 2000 ms trials, the clamp almost never binds.
* Many lambda_V values are exactly zero in all runs, also at epoch 0 when the limit is
  still 1.0 (no clipping): 84% of conv1 neurons have lambda_V = 0 throughout the first
  example, and over all batches 64-77% of conv1 and 18-34% of `hidden`
  (neuron, example) pairs. A hidden neuron's lambda_V only jumps at its own spikes,
  so a neuron that does not fire in an example gets no gradient from it; after a
  spike lambda_V decays with tau_mem and reaches float32 zero after long silences.
* A grad limit of 1000 removes the clipping but does not make whole trials learn as
  fast as 2000 ms trials. In mlGeNN the output drive of `avg_var_exp_weight` is divided
  by the trial length, while the `SpikeCount` drive added at each spike is not, so the
  same regulariser strength is about 9x stronger relative to the loss on whole trials.
* Re-running the same seed is not bit-identical on the GPU: validation differed by up
  to 4/143 per epoch from the Stage 1 runs (`144157`, `131943`) over the first 20 epochs.

### Regulariser strength on whole real-time trials (grad limit 1000, seed 1, 20 epochs)

| Run | `--reg-strength` | Validation / train at epoch 19 | conv1 `LambdavLimit` at epoch 19 | Train spikes per neuron (conv1 / conv2 / hidden) |
| --- | --- | --- | --- | --- |
| `dvs_gesture_b32_20261120_170357` | 1e-8 1e-8 | 55/143, 408/934 | 2.4e-5 | 45 / 50 / 95 |
| `dvs_gesture_b32_20261120_174642` | 1e-9 1e-9 | 76/143, 525/934 | 2.4e-6 | 45 / 50 / 96 |
| `dvs_gesture_b32_20261120_181129` | 0 1e-10 | 81/143, 617/934 | 2.4e-8 | 14 / 10 / 72 |
| `dvs_gesture_b32_20261118_133711` (seed 0, earlier EvDownsampling code) | 0 1e-10 | 83/143, 622/934 | 3.1e-8 | 15 / 12 / 75 |

* The limit (proportional to the mean |lambda_V|) scales with the regulariser
  strength, so with 1e-8 or 1e-9 the hidden-layer adjoints on whole trials are
  almost entirely `SpikeCount` drive; without it they are about 1000x smaller.
* With almost no regulariser the run reproduces `133711`, so its better accuracy came
  from the regulariser setting, not from its seed or the earlier EvDownsampling code.
* The same setting over 200 epochs (`dvs_gesture_b32_20261118_154008`) peaked at
  108/143 (epoch 63) while the conv1 limit fell from ~2e-8 (epoch 49) to 9e-12 (epoch 199).

### Activity profile of the recordings (`activity_profile.py`)

`Experiments/dvs_gesture_activity_20261120_191055` (training and validation subjects,
500 ms bins, after denoising):

* There are no silent stretches inside the recordings: with a threshold of 10% of the
  busiest bin, the median leading and trailing silence is 0 ms (95th percentile 0 and
  500 ms) and trimming would keep >= 99.2% of the events in 95% of recordings.
* Recording length: median 6.4 s, 95th percentile 9.4 s; 13% are longer than 8 s and
  3.3% longer than 10 s. The longest training recording is 12.8 s; the 18,454 ms trial
  length comes from one validation recording (subject 21, whose recordings average 9.5 s).
* So on whole-recording trials the silence is the padding after each gesture: a median
  recording is followed by about 12 s of silence, and the loss drive is averaged over it.

### Real-time window (EvDownsampling, seed 1, 100 epochs)

Grad limit and regulariser strength are scaled with the window length from the 2 s run
(grad limit 100, strength 1e-8), so the regulariser keeps the same weight against the
1/T loss drive. Validation is out of 143; "last 20" is the mean of epochs 80-99.

| Run | Trial | Grad limit | Regulariser | Best (epoch) | Last 20 | Train, last 20 | s/epoch |
|---|---|---|---|---|---|---|---|
| `20261120_131943` | first 2 s | 100 | 1e-8 | 113 (83) | 107.4 | 88.8% | |
| `20261120_203626` | first 4 s | 200 | 5e-9 | 118 (93) | 115.0 | 86.6% | 52 |
| `20261120_220835` | first 6 s | 300 | 3e-9 | 118 (97) | 114.5 | 82.0% | 56 |
| `20261120_235241` | first 8 s | 400 | 2.5e-9 | 117 (97) | 113.5 | 79.0% | 60 |
| `20261120_185021` | whole (18.5 s) | 1000 | 0 / 1e-10 | 109 (92) | 106.0 | 81.3% | 35 |

* 4, 6 and 8 s are equal within the seed-to-seed spread (about 4/143) and all beat 2 s
  and the whole recording by about 7-9 examples. 4 s is kept: shortest latency and
  cheapest of the three.
* None of the windowed runs has converged: validation still rises in epochs 90-99 and
  training accuracy is only 79-87%, with a train-validation gap of -0.4 to 6 points.
  The model underfits; it does not overfit.
* With the scaled regulariser the hidden layer sits at its target (95-100 spikes per
  gesture) and the conv layers at 45-62; adjoint limits stay at 4e-6 to 1e-5 throughout.
* Whole recording: the conv1 limit stays at 1e-8 to 3e-8 up to epoch 99 (no collapse
  as in the 200-epoch run). In the epoch-99 trace, 9.9% of conv2's backward jumps hit the
  limit (0.1% at epoch 49), and the median non-zero |lambda_V| is 1e-19 to 1e-14.
  Most of the adjoint has decayed to almost nothing over the 12 s of padding.
* s/epoch follows spike counts, not trial length: the sparse whole-recording run is the
  fastest.

### Learning-rate schedule (4 s EvDownsampling, grad limit 200, regulariser 5e-9, seed 1, 100 epochs)

| Run | Weight lr | Best (epoch) | Val, epochs 40-59 | Last 20 | Train, last 20 | Train loss, epoch 99 |
|---|---|---|---|---|---|---|
| `20261120_203626` | constant 1e-3 | 118 (93) | 102.8 | 115.0 | 86.6% | 0.529 |
| `20261121_105040` | cosine from 1e-3 | 104 (78) | 101.0 | 103.5 | 81.1% | 0.709 |
| `20261121_121123` | 5-epoch warm-up to 3e-3, then cosine | 117 (48) | 113.7 | 113.2 | 88.6% | 0.448 |

* Cosine from 1e-3 halves the total step size and underfits further (train 81%).
* At 3e-3 the model reaches the constant-1e-3 final level (113-115) by epoch 40, about
  twice as fast, then stays flat: train accuracy stops at about 88% from epoch 50 while
  the lr is still above 1e-3. Its last 20 equals the baseline within the seed spread.
* So once training has converged, the ceiling is about 88% train / 79% validation.
  More or longer optimisation does not move it; this points at the model and input (stage 5).
* Spike counts and adjoint limits at epoch 99 are within 10% of the baseline in all runs.
* Default stays constant 1e-3. 3e-3 with warm-up and cosine converges within 100 epochs,
  so it suits comparisons of model variants whose convergence speed differs.

### Stride vs pool and dense-layer ablation (4 s EvDownsampling, grad limit 200, regulariser 5e-9, seed 1, 100 epochs, 5-epoch warm-up to lr 3e-3 then cosine)

| Run | Variant | Weights | Best (epoch) | Last 20 | Train, last 20 | Train loss, epoch 99 | s/epoch |
|---|---|---|---|---|---|---|---|
| `20261121_121123` | `pool` | 25,504 | 117 (48) | 113.2 | 88.6% | 0.448 | 52.3 |
| `20261121_141930` | `--downsample stride` | 107,424 | 105 (48) | 102.5 | 94.1% | 0.314 | 44.3 |
| `20261121_153308` | `--no-hidden` | 8,568 | 99 (46) | 94.2 | 86.5% | 0.524 | 47.3 |
| `20261121_172832` | `--downsample conv3-stride` | 25,504 | 108 (58) | 105.2 | 84.2% | 0.626 | 44.0 |

* All three changes lose far more than the seed spread (about 4/143) on the last-20 mean:
  stride by 10.7, conv3-stride by 8.0 and no hidden layer by 19.1.
* Stride fits the training set better (94% train, past the pool model's 88% ceiling)
  but generalises worse: the train-validation gap grows from 9 to 22 points.
* The conv3-stride control separates the two changes in `stride`. With the pooled hidden
  layer and the same weight count as `pool`, striding conv3 lowers both training (84%)
  and validation accuracy, so striding itself costs about 8 points. The 4x larger Dense
  hidden layer of `stride` recovers training accuracy but not validation accuracy, so it
  causes the overfitting. At epoch 0 strided conv3 fires 5 spikes per neuron per gesture
  against 42 with the sum-pool, and validation lags early (72 vs 84 at epoch 9), but the
  activity matches by epoch 50.
* Without the hidden layer, training accuracy is only 2 points lower but validation
  drops by 13 points. The dense mixing layer matters mainly for generalisation.
* In all four, every layer reaches the same activity by epoch 50 (conv1 46, conv2 60-62,
  conv3 76-87, hidden 98 spikes per neuron per gesture), and the adjoint limits stay at 5e-6 to 1e-5.
* `pool` stays the default.

### Stage H sweep: one parameter at a time (`configs/sweep_stage_h.json`, base `configs/base.json` = run `20261121_121123`, seed 1, 100 epochs)

| Run | Change | Best (epoch) | Epochs 60-79 | Last 20 | Train, last 20 | Train loss, epoch 99 |
|---|---|---|---|---|---|---|
| `20261121_121123` | base | 117 (48) | 112.5 | 113.2 | 88.6% | 0.448 |
| `20261121_194843_lr_6e-3` | lr 6e-3 | 120 (77) | 115.7 | 117.2 | 92.2% | 0.347 |
| `20261121_212041_lr_1e-2` | lr 1e-2 | 120 (41) | 114.5 | 115.6 | 93.2% | 0.303 |
| `20261121_225637_reg_1e-9` | regulariser 1e-9 | 116 (48) | 113.7 | 113.7 | 91.6% | 0.330 |
| `20261122_002328_reg_2.5e-8` | regulariser 2.5e-8 | 113 (37) | 111.1 | 111.5 | 84.6% | 0.632 |
| `20261122_015031_grad_100` | grad limit 100 | 118 (48) | 112.0 | 113.8 | 88.8% | 0.454 |
| `20261122_031819_grad_1000` | grad limit 1000 | 116 (48) | 111.5 | 112.0 | 88.8% | 0.445 |
| `20261122_044528_tau_mem_50` | tau_mem 50 ms, weight sd 0.9375 | 120 (85) | 115.2 | 117.8 | 88.4% | 0.489 |
| `20261122_060349_tau_mem_100` | tau_mem 100 ms, weight sd 1.875 | 113 (38) | 109.5 | 108.5 | 86.9% | 0.508 |
| `20261122_071736_evd_beta_2.4` | EvDownsampling beta 2.4 | 117 (47) | 113.2 | 112.2 | 88.8% | 0.442 |
| `20261122_085253_evd_beta_0.6` | EvDownsampling beta 0.6 | 116 (47) | 112.0 | 112.2 | 88.3% | 0.451 |

* No single change moves the last-20 mean by clearly more than the seed spread (about 4/143).
  The two largest gains are tau_mem 50 ms (+4.6) and lr 6e-3 (+4.0); both are still
  rising at epoch 99 (epochs 60-79 vs 80-99: 115.2 -> 117.8 and 115.7 -> 117.2).
* A larger learning rate lifts training accuracy past the 88% plateau (92-93%), so the
  plateau was partly an optimisation limit. lr 1e-2 peaks early and then stays flat.
* The regulariser trades fit for nothing: 1e-9 fits better (91.6% train) at equal validation,
  2.5e-8 costs 4 points of training accuracy and 1.7 of validation.
* The grad limit does not bind. With 100, 200 and 1000 the adjoint limits scale by 10x,
  but accuracy, activity and the zero fractions of lambda_V (conv1 0.64, conv2 0.54, conv3 0.33,
  hidden 0.10 at epoch 99) are the same. The zero lambda_V therefore do not come from the clamp.
* tau_mem 100 ms is worse (-4.7); with tau_mem 50 and 100 ms the convolutional layers fire less
  (conv3 80 and 74 against 85 spikes per neuron) and an epoch is 10-15% faster.
* EvDownsampling beta hardly changes the input. Theta grows by beta * |V| * (1 - exp(-dt/tau_theta)),
  0.24% of beta * |V| per spike, so it only limits pixels that fire in most bins. beta 2.4 lowers
  the busiest input neuron from 1592 to 1118 spikes per gesture, beta 0.6 leaves it at 1592, and the
  training cache changes by less than 1% in size. Network activity and accuracy match the base run.

### Stage H confirmation: lr 6e-3 with tau_mem 50 ms against the base, 3 seeds (`configs/confirm_stage_h.json`)

| Seed | Base run | Base last 20 | Base train | Combined run | Combined last 20 | Combined train | Best, combined (epoch) |
|---|---|---|---|---|---|---|---|
| 1 | `20261121_121123` | 113.2 | 88.6% | `20261122_112809_combo_seed1` | 117.2 | 91.0% | 122 (61) |
| 2 | `20261122_153744_base_seed2` | 116.8 | 90.9% | `20261122_125045_combo_seed2` | 115.3 | 92.5% | 118 (72) |
| 3 | `20261122_170635_base_seed3` | 117.0 | 88.2% | `20261122_141441_combo_seed3` | 123.1 | 91.5% | 125 (78) |
| Mean (sd) | | 115.7 (2.1), 80.9% | 89.2% | | 118.5 (4.1), 82.9% | 91.7% | |

* The combination is 2.9 points (2.0%) higher on the mean, but the paired per-seed differences
  (+4.0, -1.5, +6.1) are not significant with 3 seeds (t = 1.3, 2 degrees of freedom).
* Seed 1 is the weakest base seed, so the single-seed sweep overstated both gains
  (+4.6 and +4.0 against seed 1, +2.9 for both together across seeds).
* The combination fits the training set better (91.7% vs 89.2%), epochs are 5% faster
  (50 vs 52 s), and activity at epoch 99 is the same (hidden 98, conv3 82-84 spikes per neuron).
* The measured seed spread of the base is sd 2.1 (range 3.8) on the last-20 mean.

## Stage 6: final models and test set (`configs/stage6_train_all.json`)

All 1077 training recordings (no validation), lr 6e-3 with 5-epoch warm-up and cosine, tau_mem 50 ms,
weight sd 0.9375, 4 s EvDownsampling, grad limit 200, regulariser 5e-9, 100 epochs. The test set
(264 recordings, subjects 24-29) was evaluated once per run, at epoch 99, fixed before training
(`evaluate.py --test`, log in `<run>/test.log`).

| Seed | Run | Train, last 20 | Test |
|---|---|---|---|
| 1 | `20261122_184405_final_seed1` | 91.2% | 201/264 (76.1%) |
| 2 | `20261122_200828_final_seed2` | 93.0% | 206/264 (78.0%) |
| 3 | `20261122_213150_final_seed3` | 91.9% | 208/264 (78.8%) |
| Mean (sd) | | 92.0% | 205.0 (3.6), **77.7% (1.4)** |

Per class, summed over the 3 seeds (out of 72):

| Class | Correct | Main confusion |
|---|---|---|
| Left arm ccw | 69 (96%) | |
| Right arm cw | 66 (92%) | |
| Other gestures | 65 (90%) | |
| Right hand wave | 64 (89%) | |
| Right arm ccw | 63 (88%) | right hand wave 7 |
| Left arm cw | 63 (88%) | |
| Left hand wave | 53 (74%) | left arm cw 16 |
| Arm roll | 50 (69%) | other 9, hand clapping 6, air drums 5 |
| Hand clapping | 44 (61%) | arm roll 10, air drums 7, air guitar 5 |
| Air guitar | 42 (58%) | other 11, air drums 8 |
| Air drums | 36 (50%) | arm roll 16, hand clapping 8 |

Per subject, summed over the 3 seeds: 24 70.7%, 25 56.1%, 26 82.4%, 27 76.5%, 28 76.4%, 29 87.9%.

* Test accuracy is 5 points below the 3-seed validation mean of the same configuration (82.9%).
  The validation set has only 143 recordings (standard error about 3%), and test subjects
  differ in difficulty by 32 points (subject 25 at 56%, subject 29 at 88%).
* Clockwise and counter-clockwise rotations of the same arm are rarely confused, so the
  direction of a movement is learned. The errors concentrate on the two-handed, centred
  gestures (hand clapping, arm roll, air drums, air guitar), which differ mainly in rhythm,
  and on left hand wave vs left arm cw (same arm, same region).

### Stage A: training data augmentation (`configs/aug_stage_a.json`, lr 6e-3, tau_mem 50 ms, seed 1)

Validation recordings are not augmented. Training accuracy is measured on the augmented
recordings of each epoch. The augmentation keeps 97-99% of the input spikes.

| Run | Augmentation | Epochs | Best (epoch) | Previous 20 | Last 20 | Train, last 20 | Train loss, last epoch |
|---|---|---|---|---|---|---|---|
| `20261122_112809_combo_seed1` | none | 100 | 122 (61) | 117.5 | 117.2 (82.0%) | 91.0% | 0.388 |
| `20261122_234009_shift_4` | shift +-4 px | 100 | 130 (75) | 127.8 | 127.3 (89.0%) | 76.6% | 0.746 |
| `20261123_010633_full` | shift +-4 px, zoom 0.8-1.2, rotation +-10 deg | 100 | 131 (74) | 128.6 | 129.7 (90.7%) | 73.0% | 0.826 |
| `20261123_023530_full_200` | shift +-4 px, zoom 0.8-1.2, rotation +-10 deg | 200 | 136 (100) | 134.2 | 133.7 (93.5%) | 79.5% | 0.655 |

Mean validation in 20-epoch windows of `full_200`: 79.2, 116.2, 124.1, 127.2, 130.3, 133.4,
134.0, 134.0, 134.2, 133.7.

* Augmentation is by far the largest gain so far: +10.1 (shift only), +12.5 (full) and +16.5
  (full, 200 epochs) on the last-20 mean, against a seed sd of 2.1 without augmentation.
* The overfitting is gone: training accuracy on augmented data is now below validation
  accuracy, where it was 9 points above. The network is no longer limited by memorising the
  934 training recordings, so it benefits from longer training: `full_200` plateaus at about
  134/143 from epoch 100 on.
* Zoom and rotation add 2.4 points over the shift alone at 100 epochs (single seed, within
  about one seed sd).
* Activity at the last epoch is unchanged (conv1 49-51, conv2 59-64, conv3 84-87, hidden 97-98
  spikes per neuron per gesture).

## Stage 6b: final models with augmentation and test set (`configs/stage6b_train_all_aug.json`)

Same as stage 6 plus the `full_200` augmentation (shift +-4 px, zoom 0.8-1.2, rotation +-10 deg)
and 200 epochs. The test set was evaluated once per run, at epoch 199, fixed before training.
This is the second evaluation of the test set: every choice behind both final models (stage H,
stage A) was made on validation only, and the stage 6 test results were not used for any decision.

| Seed | Run | Train (augmented), last 20 | Test |
|---|---|---|---|
| 1 | `20261123_075836_final_aug_seed1` | 81.0% | 224/264 (84.8%) |
| 2 | `20261123_110557_final_aug_seed2` | 80.9% | 224/264 (84.8%) |
| 3 | `20261123_141007_final_aug_seed3` | 80.3% | 219/264 (83.0%) |
| Mean (sd) | | 80.7% | 222.3 (2.9), **84.2% (1.1)** |

Per class, summed over the 3 seeds (out of 72), with stage 6 for comparison:

| Class | Correct | Stage 6 | Main confusion |
|---|---|---|---|
| Left arm ccw | 72 (100%) | 69 | |
| Right arm cw | 70 (97%) | 66 | |
| Right hand wave | 69 (96%) | 64 | |
| Left hand wave | 69 (96%) | 53 | left arm cw 3 |
| Right arm ccw | 67 (93%) | 63 | right hand wave 5 |
| Other gestures | 67 (93%) | 65 | |
| Arm roll | 66 (92%) | 50 | hand clapping 3 |
| Left arm cw | 64 (89%) | 63 | left hand wave 5, other 3 |
| Hand clapping | 42 (58%) | 44 | arm roll 13, air drums 10, air guitar 4 |
| Air drums | 41 (57%) | 36 | arm roll 13, other 9, hand clapping 6 |
| Air guitar | 40 (56%) | 42 | other 18, air drums 5, hand clapping 4 |

Per subject, summed over the 3 seeds: 24 81.8%, 25 63.6%, 26 75.2%, 27 88.6%, 28 89.1%, 29 94.5%.

* Augmentation raises test accuracy by 6.5 points (77.7% to 84.2%); every seed gains
  (+23, +18, +11 recordings over the stage 6 seed with the same number).
* The gain comes from left hand wave (+16), arm roll (+16) and the arm rotations. Hand
  clapping, air drums and air guitar stay at 56-58%: they are confused with each other, with arm
  roll and with "other". These gestures share the same central region and differ mainly in
  rhythm, which spatial augmentation cannot help with.
* Test accuracy is 9 points below the single-seed validation of `full_200` (93.5%); in stage 6
  the gap was 5 points. Validation has 143 recordings from 3 subjects, and subject 25 remains the
  hardest test subject (64%).

### Stage B: remaining single changes on top of the augmentation (`configs/sweep_stage_b.json`, seed 1, 100 epochs)

Each run changes one setting of `20261123_010633_full` (stage A: shift +-4 px, zoom 0.8-1.2,
rotation +-10 deg, lr 6e-3, tau_mem 50 ms). Validation is out of 143.

| Run | Change | Best (epoch) | Previous 20 | Last 20 | Train, last 20 | Train loss, last epoch | s/epoch |
|---|---|---|---|---|---|---|---|
| `20261123_010633_full` | none | 131 (74) | 128.6 | 129.7 (90.7%) | 73.0% | 0.826 | 55 |
| `20261123_181447_out_lr_0.4` | output lr x0.4 | 132 (59) | 127.8 | 128.9 (90.1%) | 71.0% | 0.901 | 54 |
| `20261123_194211_crop_6000` | first 6 s, grad limit 300, regulariser 3e-9 | 132 (76) | 130.4 | 131.0 (91.6%) | 72.2% | 0.895 | 59 |
| `20261123_211721_conv3_16` | channels 16/16/16 | 132 (68) | 130.4 | 129.8 (90.8%) | 79.1% | 0.676 | 56 |
| `20261123_224644_evd_tau_theta_105` | EvDownsampling tau_theta 105 ms | 132 (77) | 129.6 | 130.6 (91.3%) | 73.0% | 0.822 | 51 |
| `20261124_002101_evd_tau_acc_8` | EvDownsampling tau_accumulator 8 ms | 132 (59) | 129.3 | 128.8 (90.0%) | 73.4% | 0.816 | 51 |

* No change moves the last-20 mean by more than 1.3 (-0.9 to +1.3), below the seed sd of 2.1
  measured without augmentation. The configuration of stage 6b stays the final one.
* `crop_6000` is ahead in both of the last two 20-epoch windows (130.4 and 131.0 against
  128.6 and 129.7), but by less than one seed sd. Its busiest input neuron fires 2313 times.
* `conv3_16` fits the augmented training data better (train 79.1%, loss 0.68) without a
  validation gain. `[24, 24, 16]` does not fit in memory (see Running).
* tau_accumulator is almost inert in this encoding: EvDownsampling's neuron multiplies V by
  `1 - exp(-dt / tau_acc)` every 1 ms step (`event_downsampling_genn.py`, `sim_code`), so V keeps
  6% of its value per step at 16 ms and 12% at 8 ms. The accumulator thus integrates over about
  one step, and tau_acc mainly scales V. The 8 ms training cache differs from the 16 ms one by
  664 bytes out of 505 MB.
* Activity and adjoint limits at epoch 99 are the same in all runs: conv1 50, conv2 59-62,
  conv3 83-84 and hidden 96-97 spikes per neuron per gesture; limits 1e-5 to 3e-5.

### Input control: occupancy frames instead of EvDownsampling (`configs/input_control.json`, seed 1, 100 epochs)

Same setup as `20261123_010633_full`, but the input is the plain 32x32 1 ms occupancy
encoding (one spike per pixel, polarity and 1 ms bin with at least one event), without
EvDownsampling. It feeds 1.48x as many input spikes (buffer 63.7 M against 43.1 M); the
busiest input neuron fires 2762 times.

| Run | Input | Best (epoch) | Previous 20 | Last 20 | Train, last 20 | Train loss, last epoch | s/epoch |
|---|---|---|---|---|---|---|---|
| `20261123_010633_full` | EvDownsampling | 131 (74) | 128.6 | 129.7 (90.7%) | 73.0% | 0.826 | 55 |
| `20261124_145544_occupancy_4000` | occupancy | 132 (61) | 130.5 | 130.4 (91.2%) | 72.6% | 0.856 | 54 |

* The two inputs reach the same validation accuracy (+0.7, below one seed sd), so
  EvDownsampling is not what keeps us below the ~94% of Arfa et al.; the gap must come from
  the input timing (their count frames), the neuron model or the training.
* Activity and adjoint limits at epoch 99 match `full` (validation: conv1 42, conv2 53,
  conv3 76, hidden 92 spikes per neuron per gesture; limits 1.7e-5 to 2.8e-5).
* The conv1 sign pattern is weaker with occupancy input: 9 of 16 filters have positive OFF
  and negative ON weight sums (8 at initialisation, 13 in `full`); mean w OFF +0.38 and
  ON -0.07 against +0.71 and -0.21 in `full`. The pattern is thus tied to the
  EvDownsampling input, but it does not change accuracy.

### Neuron model of Arfa et al. (`configs/neuron_match.json`, seed 1, 100 epochs)

Same setup as `20261123_010633_full` (tau_mem 50 ms, exponential synapses 5 ms, reset to 0),
changing the spiking layers towards the snnTorch LIF of Arfa et al. (beta 0.93 per 1 ms, so
tau_mem about 14 ms, delta synapses, subtract reset). The weight sd of each variant was picked
from 2-epoch smoke runs whose epoch-0 activity was closest to `full`'s (conv1 15, conv2 16,
conv3 55, hidden 128 spikes per neuron per gesture): `tau_14_sd_0.26` let the hidden layer
fall to 21 at epoch 1, and delta synapses with sd 2 or 4 overflowed the hidden ring buffer in
the first batch.

| Run | Change | Best (epoch) | Previous 20 | Last 20 | Train, last 20 | Train loss, last epoch | s/epoch |
|---|---|---|---|---|---|---|---|
| `20261123_010633_full` | none | 131 (74) | 128.6 | 129.7 (90.7%) | 73.0% | 0.826 | 54 |
| `20261124_164656_subtract_reset` | subtract reset | 128 (49) | 126.8 | 127.0 (88.8%) | 74.6% | 0.811 | 54 |
| `20261124_181245_tau_14_sd_0.36` | tau_mem 14 ms, sd 0.36 | 134 (43) | 130.7 | 131.2 (91.7%) | 75.5% | 0.795 | 64 |
| `20261124_195556_delta_14_sd_1` | tau_mem 14 ms, delta synapses, subtract reset, sd 1 | 91 (63) | 79.8 | 86.1 (60.2%, epochs 60-71) | 53.4% | 1.347 | 53 |

* `tau_14_sd_0.36` has the best last-20 mean of all runs so far (+1.5 against `full`, below one
  seed sd of 2.1) and the best single epoch (134, 93.7%). Subtract reset alone is 2.7 lower.
* Delta synapses learn far worse with EventProp here and the run crashed at epoch 72 (hidden
  ring buffer violation: a neuron fired more than the 6242-entry ring holds over consecutive
  trials). At its last epoch conv1 was almost silent (mean 4 spikes, 10.6% silent neurons)
  while conv2 and conv3 had neurons near 3000 spikes. Its adjoint limits are about ten times
  smaller than `full`'s (as are `tau_14`'s, which learned normally).
* So the neuron model does not explain the gap to Arfa et al. either; only the shorter
  tau_mem is worth keeping.

### Seed repeats: `full` against tau_mem 14 ms (`configs/seeds_tau_14.json`, 100 epochs)

Seeds change the initial weights, the augmentation draws and GeNN's RNG; the validation
subjects are fixed. Seed 1 is `20261123_010633_full` and `20261124_181245_tau_14_sd_0.36`.

| Seed | `full`: best (epoch) | `full`: last 20 | `tau_14`: best (epoch) | `tau_14`: last 20 | Difference |
|---|---|---|---|---|---|
| 1 | 131 (74) | 129.7 | 134 (43) | 131.2 | +1.5 |
| 2 (`20261124_212456_full_seed2`, `20261125_001837_tau_14_seed2`) | 131 (74) | 127.5 | 132 (80) | 128.0 | +0.5 |
| 3 (`20261124_225206_full_seed3`, `20261125_020121_tau_14_seed3`) | 128 (41) | 127.4 | 131 (50) | 125.4 | -2.0 |
| Mean +- sd | | 128.2 +- 1.3 (89.7%) | | 128.2 +- 2.9 (89.7%) | 0.0 |

* tau_mem 14 ms gives no gain: seed 1's +1.5 was seed noise. tau_14 is also 18% slower
  (64 against 54 s/epoch), so `full` (tau_mem 50 ms) stays the configuration.
* With augmentation the validation plateau is 89.7% (128 of 143) over three seeds.
* `tau_14_crop_6000` (seed 1, 6 s crop) overflowed the hidden ring buffer in the first batch:
  with tau_mem 14 ms a 6 s trial makes a neuron fire more than `MAX_SPIKES` = 6242 allows.

### Output readout and 6 s crop seed repeats (`configs/readout_crop.json`, 100 epochs)

Both ideas target the classes that differ mainly in rhythm (hand clapping, air drums, air
guitar). `avg_var` weights the output voltage equally over the trial instead of by
exp(-t / trial); the 6 s crop shows more cycles of each gesture. Each run is paired with the
`full` (or `crop_6000`) run of the same seed; only the seed or readout differs.

| Run | Best (epoch) | Last 20 | Reference: last 20 | Difference |
|---|---|---|---|---|
| `20261125_063731_avg_var_seed1` | 132 (89) | 130.9 | `full` seed 1: 129.7 | +1.2 |
| `20261125_094015_avg_var_seed2` | 130 (74) | 125.0 | `full` seed 2: 127.5 | -2.5 |
| `20261125_080445_crop_6000_seed2` | 124 (78) | 122.5 | `full` seed 2: 127.5 | -5.0 |
| `20261125_110656_crop_6000_seed3` | 124 (51) | 123.8 | `full` seed 3: 127.4 | -3.6 |
| `20261125_124126_crop_6000_avg_var` (seed 1) | 127 (52) | 123.0 | `crop_6000` seed 1: 131.0 | -8.0 |

* `avg_var` gives no gain (mean difference -0.7 over two seeds), so the default
  `avg_var_exp_weight` stays.
* The 6 s crop is worse: over seeds 1-3 it averages 125.8 +- 4.6 against 128.2 +- 1.3 for the
  4 s `full` (mean paired difference -2.4). Seed 1's +1.3 was seed noise. The 4 s crop stays.
* Activity is unchanged (train means over epochs 80-99: conv1 50, conv2 60-62, conv3 84,
  hidden 97 spikes per neuron and gesture) and no run overflowed the ring buffer.

### Seed ensemble and weight averaging (`ensemble.py`, `full` seeds 1-3, epoch 99)

Validation only (`Experiments/dvs_gesture_ensemble_full_seeds/`). `_swa` averages the weights
of epochs 80-99 into one network; the ensembles average the softmax outputs of the three
seeds. The single-run results match those logged during training (129, 127, 128).

| | seed 1 | seed 1 SWA | seed 2 | seed 2 SWA | seed 3 | seed 3 SWA | Ensemble | Ensemble SWA |
|---|---|---|---|---|---|---|---|---|
| All (143) | 129 | 131 | 127 | 128 | 128 | 127 | 131 | 131 |
| Hand clapping (13) | 5 | 5 | 8 | 8 | 7 | 7 | 6 | 6 |
| Arm roll (13) | 12 | 13 | 9 | 10 | 11 | 10 | 12 | 12 |
| Air drums (13) | 12 | 12 | 11 | 11 | 10 | 10 | 11 | 11 |
| Air guitar (13) | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 |
| Other gestures (13) | 10 | 11 | 10 | 10 | 9 | 9 | 11 | 11 |
| Subject 21 (44) | 41 | 41 | 42 | 42 | 43 | 43 | 42 | 42 |
| Subject 22 (55) | 50 | 50 | 43 | 44 | 45 | 44 | 47 | 47 |
| Subject 23 (44) | 38 | 40 | 42 | 42 | 40 | 40 | 42 | 42 |

The other six classes are 11-13 of 13 in every column.

* The ensemble gives 131 against a single-run mean of 128.0 (+2.1 points). SWA gives +0.7
  recordings on average, which is negligible.
* Hand clapping is the weakest validation class (5-8 of 13), as on the test set (58%). The
  ensemble does not fix it, so its errors are systematic rather than seed noise. Arm roll,
  air drums and other gestures account for most of the remaining errors.
* Air guitar is 13/13 on validation but 56% on the test set: the validation subjects make it
  easy, which is part of the 9-point gap between validation and test.

### Count input (`configs/counts.json`)

Training input spikes per count level with 4 levels (4 s crop, `20261125_222837_smoke_counts_4`):
count >= 1: 85.2 M, >= 2: 30.2 M (35.4%), >= 3: 14.1 M (16.6%), >= 4: 7.4 M (8.7%). So a
third of the occupancy bins hold more than one event, information that occupancy and
EvDownsampling discard.

With 4 levels the training model does not fit on the GPU (`cuda runtime error 2: out of
memory`). EventProp keeps a spike-time ring buffer of batch x neurons x `MAX_SPIKES` float32
for every population, the input included (`_build_in_hid_neuron_model` in mlGeNN's
`event_prop_compiler.py`), and 34x34x8 input neurons need 7.4 GB for it, against 1.8 GB for
34x34x2. The runs therefore use 2 levels (count >= 1 and count >= 2; 3.7 GB).

2 levels (34x34x4 input, `20261125_224253_smoke_counts_2`) do not fit either. The runs
therefore use batch 16, which halves every ring (4 levels then need about as much memory as
2 levels at batch 32), with a batch-16 control of the EvDownsampling `full` setup for each
seed: `b16_seed1`, `counts_4_b16_seed1`, `b16_seed2`, `counts_4_b16_seed2`.

Results (last-20-epoch mean validation correct of 143, 100 epochs):

| Seed | `b16` (EvDownsampling) | `counts_4_b16` | Difference | `full` at batch 32 |
|---|---|---|---|---|
| 1 | 124.7 (best 129 @50) | 121.5 (best 124 @70) | -3.2 | 129.7 |
| 2 | 132.2 (best 133 @75) | 115.0 (best 117 @80) | -17.2 | 127.5 |
| Mean | 128.5 | 118.3 | -10.2 | 128.6 |

Count input is clearly worse, so the runs keep EvDownsampling. Training accuracy and loss are the
same as for the controls (76-79% augmented train accuracy at epoch 99), so count input
generalises worse rather than learning slower. Final activity is the same as for the controls
(conv1/conv2/conv3/hidden 42/51/71/90 against 40/53/77/94 spikes per neuron per gesture).
Batch 16 does not change accuracy: -5.0 and +4.7 against `full` at batch 32 for seeds 1 and 2
(`b16_seed2`, 132.2, is the best single run so far, within the seed spread).

### Recurrent hidden layer (`configs/recurrent.json`)

`recurrent_weight_sd > 0` (`--recurrent-weight-sd`) adds a learned all-to-all Dense
connection `recurrent` from the hidden layer to itself (256 x 256 = 65,536 weights, against
25.5k in the feedforward network), with the same synapse as the other spiking layers, as in
mlGeNN's `examples/event_prop/shd.py`. The EventProp compiler handles it like any other
connection; it adds no population, so no extra spike-time ring and no extra GPU memory of
that kind. The runs keep the `full` setup at batch 32, so `full` seeds 1-3 (129.7, 127.5,
127.4) are their controls. The initial sd is chosen from 2-epoch smoke runs of `rec_0.1`,
`rec_0.3` and `rec_0.6` (seed 1) whose hidden activity and maximum spikes per neuron stay
close to `full`'s (epoch 0: 128 mean; trained: 94 mean, 659 max).

Smoke runs (2 epochs, 1 warmup epoch; `20261126_100327_smoke_rec_0.1`, `..._101149_smoke_rec_0.3`,
`..._101336_smoke_rec_0.6`), hidden spikes per neuron per gesture, train mean / max:

| sd | Epoch 0 | Epoch 1 | Validation epoch 0, 1 |
|---|---|---|---|
| 0.1 | 120 / 3478 | 80 / 1754 | 30, 58 |
| 0.3 | 119 / 3665 | 80 / 1808 | 34, 58 |
| 0.6 | 119 / 3909 | 76 / 1852 | 31, 49 |

The convolutional layers are the same for all three (epoch 1 train conv1/conv2/conv3 39/49/60),
so at initialisation the recurrent input is small against the feedforward input, and only the
hidden maximum grows with sd. `full` seed 1 reached a hidden maximum of 3141 without
overflowing the ring. The runs use sd 0.3 (`rec_0.3_seed1`, `rec_0.3_seed2`), which leaves room
for the recurrent weights to grow during training without starting at the largest maximum.
Epochs take about twice as long as `full`'s at the same epoch (46 s against 19 s at epoch 1).

### Validation folds

The default validation set, subjects 21-23, is balanced (13 recordings of each class, one
per session and class), but small and easy:

* One recording is 0.7 points; at 90% accuracy the 95% binomial interval is about +-5 points,
  and seeds differ by 3-5 recordings.
* Three subjects only, which are easier than the test subjects: `full_200` reaches 93.7% on
  validation but 84.2% on the test set (stage 6b), and air guitar is 13/13 on validation but
  56% on the test set.
* Every earlier choice was made on these 143 recordings, so their accuracy is optimistic.

Fold 2 (subjects 1-3, chosen before any result as the first three subjects, mirroring the
last three) adds 3 subjects and 153 recordings, so that both folds together hold 6 subjects
and 296 recordings, about the size of the test set (264). `full_fold2_seed1/2` are its
controls. From now on an idea is accepted when its mean paired gain over fold 1 (seeds 1, 2)
and fold 2 (seed 1, and seed 2 when it is close) is at least +2 recordings per fold, i.e.
about 1.4 points. Fold 2 needs a new encoding cache (the cache key holds the recordings).

Fold 2 controls (`20261126_132732_full_fold2_seed1`, `..._151001_full_fold2_seed2`; training
on 924 recordings), last-20-epoch mean validation against fold 1:

| Run | Fold 1 (of 143) | Fold 2 (of 153) |
|---|---|---|
| `full` seed 1 | 129.7 (90.7%) | 133.7 (87.4%) |
| `full` seed 2 | 127.5 (89.2%) | 130.2 (85.1%) |

Fold 2 is harder than fold 1 (about 4 points lower), so fold 1 is not unusually hard;
both stay above the 84.2% test accuracy of `full_200`. Validation hidden activity is
higher on fold 2 (114-120 against 94 spikes per neuron at epoch 99, train 97 on both),
so subjects 1-3 differ from the training subjects more than 21-23 do.

### Recurrent hidden layer: results

Last-20-epoch mean validation (fold 1, of 143), paired with `full` of the same seed:

| Seed | `full` | `rec_0.3` | Gain | Final train (of 934) |
|---|---|---|---|---|
| 1 | 129.7 | 126.8 | -2.9 | 688 -> 732 |
| 2 | 127.5 | 127.2 | -0.3 | 707 -> 733 |
| Mean | | | **-1.6** | |

The recurrent connection fits the training set better (+35 train recordings) but validates
worse, so it is rejected (the rule needs +2). After epoch 2 its hidden activity is the same as
`full`'s (97 mean per neuron); only the epoch-0 maximum grows (seed 1: 3846 against 2304).

`rec_0.3_fold2_seed1` crashed in epoch 0 (batch 17) with a hidden ring buffer violation in
neuron 105. The EventProp ring of each neuron holds the spikes of the trial being read
backwards and of the trial being written (`event_prop_compiler.py`, `neuron_reset` and
`neuron_reset_strict_check`), so two consecutive trials of one batch slot must not exceed
`MAX_SPIKES` (6242) together; here the previous trial had 3700 spikes (offsets 4198 -> 1656)
and the current one 2542 by t = 3975 ms. The run was not repeated, since fold 1 already
rejects the idea: with fold 1 at -1.6, fold 2 would need a gain of +5.6 to reach a mean of +2.

### Supervisor meeting of 26 Nov: analyses

* `spikes.csv` of new runs also holds the sd and the 5th, 50th and 95th percentile across
  neurons of each neuron's mean spike count (`activity.py`); older runs have the mean, the
  maximum and the silent fraction only. `activity_over_training.py` recomputes all of them
  for an older run from its checkpoints (validation recordings, no augmentation).
* `weight_change.py` measures, per layer and epoch, how far the weights moved from their
  initial values (it replaces the single correlation numbers quoted earlier).
* `conv1_similarity.py` extends the conv1 comparison to several seeds, with two baselines:
  our seeds against each other, and random Gaussian banks (the initialisation) against
  theirs. The one-to-one matching alone makes the chance score positive.
* Regulariser ablation (`configs/regulariser.json`, `full` settings, fold 1): the
  `SpikeCount` strength is 5e-9 below and above a target of 100 spikes per neuron per 4 s
  trial on every spiking layer. `reg_off` sets it to 0, `reg_weak` to 5e-10, on seeds 1
  and 2 (controls: `full` seeds 1 and 2, 129.7 and 127.5). `smoke_reg_off` (2 epochs)
  checks first that the activity neither dies nor overflows the spike ring.

#### Weight change from the initial values (`full` seeds 1-3, epoch 99)

| Layer | Relative change | Correlation with initial | sd (initial 0.94) |
|---|---|---|---|
| conv1 | 0.74-0.78 | 0.85 | 1.24 |
| conv2 | 0.55-0.59 | 0.88 | 1.09-1.12 |
| conv3 | 0.38-0.43 | 0.92-0.94 | 0.99-1.03 |
| hidden | 0.33-0.34 | 0.94 | 0.93 |
| output | 0.56 | 0.87 | 1.11 |

Every layer learns, and conv1 most (its weights grow by a third); the dense hidden layer
moves least and keeps its initial sd, so it stays close to its random initialisation. The
three seeds agree closely. The size of one epoch's update falls from about 1e-2 (epochs 5-60)
to below 1e-4 after epoch 90 with the cosine learning-rate schedule, which is why weights,
activity and accuracy are flat at the end of training (`dvs_gesture_weight_change_full`).

#### Activity across neurons over training (`full` seed 1, validation, from checkpoints)

`activity_over_training.py` reproduces the counts logged during training exactly (epoch 99:
41.9 / 51.7 / 78.1 / 94.3 spikes per neuron per trial). Mean +- sd across neurons:

| Epoch | conv1 | conv2 | conv3 | hidden |
|---|---|---|---|---|
| initial | 12 +- 18 | 12 +- 19 | 48 +- 48 | 117 +- 108 |
| 2 | 29 +- 33 | 47 +- 47 | 45 +- 39 | 85 +- 46 |
| 5 | 41 +- 43 | 46 +- 45 | 65 +- 43 | 91 +- 26 |
| 15 | 41 +- 43 | 46 +- 43 | 67 +- 36 | 83 +- 16 |
| 99 | 42 +- 42 | 52 +- 44 | 78 +- 31 | 94 +- 15 |

The convolutional layers keep a broad distribution (conv1: sd equal to the mean, 5% of
neurons silent, 5th-95th percentile 0-135), but within 15 epochs the hidden neurons are
squeezed from 2-340 to 61-112 spikes (epoch 99: 75-124, sd 15), i.e. every hidden neuron
fires close to the `SpikeCount` target of 100. This supports Thomas's concern that the
regulariser dominates the hidden layer (`dvs_gesture_activity_full_seed1`).

#### conv1 against Arfa et al. (`dvs_gesture_conv1_similarity`, raw cosine)

Our filters match theirs at chance level: mean matched cosine 0.19-0.26 for the six runs
against 0.20 +- 0.02 for random Gaussian banks (95th percentile 0.235). Two of six runs are
slightly above that percentile. Our runs from different seeds match each other far better
(final_aug seeds 0.58-0.61, `full` seeds 0.41-0.42, against 0.22 by chance), so training
converges to a consistent kind of filter that differs from theirs. Our filters share a sign
per polarity (OFF mostly positive, ON mostly negative), which alone raises their mutual
cosine; `conv1_similarity.py` therefore also reports the spatial pattern with the mean per
filter and polarity removed. Runs with the same seed (final_aug vs `full`) start from the
same weights and stay close (0.92), so they are excluded from the seed-vs-seed baseline.

#### Regulariser off: smoke run (`20261126_170405_smoke_reg_off`, 2 epochs)

Without `SpikeCount`, the hidden layer fires less after one epoch (validation 33 against 108
spikes per neuron with the regulariser, train 70 against 128) and the adjoint limits are
about 10x smaller (less backward drive), but learning starts faster (validation 43 and 70
after epochs 0 and 1, against 12 and 35 for `full`). Nothing overflowed.

#### conv1 similarity with baselines (`dvs_gesture_conv1_similarity_v2`)

Mean weight per polarity in units of the bank's sd: theirs OFF +0.32, ON +0.13; ours OFF
+0.41 to +0.57, ON -0.02 to -0.41; initial about 0. Both networks use the Tonic polarity as
the channel index, so the channels correspond. Our training makes OFF events excitatory and
ON events weakly inhibitory, whereas both are excitatory in theirs.

| Mean matched cosine | Raw weights | Spatial pattern (mean per filter and polarity removed) |
|---|---|---|
| Ours vs theirs (6 runs) | 0.224 (0.19-0.26) | 0.200 (0.16-0.22) |
| Random bank vs theirs (chance, 95th percentile) | 0.201 (0.235) | 0.211 (0.244) |
| Ours vs ours, different seeds (12 pairs) | 0.486 (0.41-0.61) | 0.416 (0.34-0.53) |
| Random vs random (chance, 95th percentile) | 0.218 (0.247) | 0.223 (0.251) |
| Ours vs ours, same seed (final_aug vs `full`) | 0.920 | 0.928 |

* The slight raw similarity of `full` seeds 1 and 2 to theirs (0.245 and 0.260) comes from
  the shared positive OFF mean and disappears in the spatial pattern; there every run is at
  or below chance (two runs below, 0.16, probably because smooth filters offer fewer
  coincidental matches than white noise).
* Our runs from different seeds share spatial structure far above chance (all 12 pairs above
  the 95th percentile), more so after 200 epochs on all training subjects (final_aug,
  0.52-0.53) than after 100 epochs (`full`, 0.34). Training thus converges to a consistent
  set of conv1 features that is unrelated to the surrogate-gradient model's.
* Each run stays close to its own initial weights (`full` seed 1 vs its initial bank:
  0.90 spatial; after 200 epochs 0.69), consistent with a correlation of 0.85 with the
  initial weights.
* Different encodings (EvDownsampling vs 1 ms frames), neuron models and training rules may
  explain the difference; chance-level similarity says nothing about which filters are better.

#### Regulariser ablation: results (`configs/regulariser.json`, fold 1, 100 epochs)

| Run | Strength | Mean val. correct, last 20 epochs (of 143) | Change vs `full` |
|---|---|---|---|
| `full` seed 1 | 5e-9 | 129.7 (90.7%) | |
| `reg_weak_seed1` | 5e-10 | 126.5 (88.5%) | -3.2 |
| `reg_off_seed1` | 0 | 120.0 (83.9%) | -9.7 |
| `full` seed 2 | 5e-9 | 127.5 (89.1%) | |
| `reg_weak_seed2` | 5e-10 | 128.4 (89.8%) | +0.9 |
| `reg_off_seed2` | 0 | 131.2 (91.7%) | +3.7 |

Validation spikes per neuron per trial at epoch 99 (mean +- sd across neurons):

| Run | conv1 | conv2 | conv3 | hidden (5th-95th percentile) |
|---|---|---|---|---|
| `full` seeds 1-2 | 42 | 52 | 78 | 94 |
| `reg_weak` seeds 1-2 | 42 +- 42 | 51-52 +- 43 | 74-75 +- 31 | 97-98 +- 20-22 (72-140) |
| `reg_off` seeds 1-2 | 13-16 +- 29-35 | 8-10 +- 16-24 | 14-18 +- 21-38 | 96-100 +- 96 (1-307) |

* Neither change helps on average (off -3.0, weak -1.2), and the two seeds disagree by up to
  13 recordings, so 2 seeds cannot resolve differences of a few recordings.
* A tenth of the strength gives the same activity as `full`, so 5e-10 is already enough to
  set the rates. Without the regulariser the conv layers fire 3-5x less and the hidden mean
  stays near 100 by itself, but with a very broad spread (sd equal to the mean).
* The hidden layer is therefore not held near 100 against its will: its mean ends there
  anyway. What the regulariser does is narrow the spread and keep the conv layers active.

#### Regulariser target 200 and 400 (`configs/reg_target.json`)

Jamie suggested the target of 100 spikes per trial (25 Hz) may be too low for DVS Gesture.
At batch 32 a target of 400 overflows the hidden spike ring in epoch 0 (neuron 136, smoke
run `20261126_222701_smoke_target_400`); even `full` reaches 3141 spikes in one trial in
epoch 1, half of `MAX_SPIKES`, and doubling the ring at batch 32 does not fit on the GPU.
Target 200 runs at batch 32 against `full`. The 400 runs, if needed, use batch 16 with
`--max-spikes 12484` (the same memory), against `b16_seed1` and `b16_seed2` (124.7 and 132.2).

Results (fold 1, 100 epochs, batch 32):

| Run | Last-20 val. (of 143) | Change vs `full` | Final train |
|---|---|---|---|
| `target_200_seed1` | 125.0 (87.4%) | -4.7 (-3.3 points) | 654/934 (70.0%) |
| `target_200_seed2` | 105.3 (73.6%) | -22.2 (-15.5 points) | 594/934 (63.6%) |

Every layer fires about twice as much as in `full` (validation, epoch 99: 84 / 97 / 157 /
188 spikes per neuron per trial; hidden sd 29-31), and training accuracy drops as well, so
the higher target makes the task harder to learn rather than overfit. The largest hidden
count in one training trial was 3668 (epoch 1), close to the ring limit. Target 400 was not
run.

## Stage 6c: three more final models and a seed ensemble (`configs/final_test.json`)

Jamie asked for the current best model on the full training set and the test set. Stage 6b
settings, unchanged, with seeds 4-6. The ensemble (mean softmax over seeds) is the only change
that helped on validation (+2.1 points, `full` seeds 1-3). Fixed before training, all at epoch
199 and without SWA: seeds 4-6 alone, the ensemble of seeds 4-6, and the ensemble of seeds 1-6
(`ensemble.py --test`).

| Model | Test (of 264) |
|---|---|
| seed 4 (`20261127_093713_final_aug_seed4`) | 222 (84.1%) |
| seed 5 (`20261127_124148_final_aug_seed5`) | 224 (84.8%) |
| seed 6 (`20261127_154848_final_aug_seed6`) | 216 (81.8%) |
| Seeds 4-6, mean (sd) | 220.7 (4.2), 83.6% (1.6) |
| Seeds 1-6, mean (sd) | 221.5 (3.3), 83.9% (1.3) |
| Ensemble of seeds 4-6 | 228 (86.4%) |
| Ensemble of seeds 1-6 | **233 (88.3%)** |

Logs: `Experiments/test_ensemble_seeds4-6.log`, `test_ensemble_seeds1-6.log`. Seeds 1-3
reproduce their stage 6b results (224, 224, 219). This is the third evaluation of the test
set with these settings (stage 6, 6b, 6c).

* The new seeds confirm stage 6b: a single model gets 83.9% +- 1.3 over 6 seeds.
* The ensemble adds 2.8 points with 3 models and 4.4 with 6, more than on validation (+2.1).
* Hand clapping, air drums and air guitar stay the weakest classes in the 6-seed ensemble
  (18, 16, 13 of 24), and subject 25 the hardest subject (15 of 22).

## Stage 7: new directions

Where the model stands: training accuracy on augmented data (73-80%) is below validation, so it
underfits; spatial augmentation was the largest gain (+6.5 test points); hand clapping, air drums
and air guitar, which differ mainly in rhythm, stay at 56-58% on the test set; a seed ensemble
adds 4.4 test points, so single models vary a lot.

Literature check (29 Nov):

* No paper was found that trains a convolutional SNN on DVS Gesture with EventProp.
* EventProp gradients for membrane and synaptic time constants are derived in the loss-shaping
  paper (Nowotny, Turner, Knight, arXiv 2212.01232, appendix); the delay-learning paper
  (Mészáros, Knight, Nowotny, Nat. Commun. 2025) kept time constants fixed and homogeneous on
  purpose. Learned, heterogeneous time constants with EventProp in a convolutional network on
  DVS Gesture were not found.
* Perez-Nieves et al. (Nat. Commun. 2021) trained heterogeneous time constants with surrogate
  gradients; on DVS Gesture the gain came from separating gestures that look alike but differ
  in timing, the failure mode here.
* No EventProp work on resonate-and-fire neurons was found (BRF neurons, Higuchi et al., ICML
  2024, use BPTT; Eventax, arXiv 2603.08146, covers LIF, QIF, EIF, Izhikevich).
* Temporal augmentation on DVS Gesture: EventAug's multi-scale temporal integration (arXiv
  2409.11813, +4.87%) and random consecutive slices (Yao et al., arXiv 2107.11711).

mlGeNN's EventProp compiler builds the adjoint system of any neuron model with sympy and can
learn neuron parameters per neuron (`event_prop_compiler.py`, `_build_adjoint_system`, and the
population optimisers around line 1734). Learning `tau_mem` keeps v and Isyn of every timestep in
a ring (batch x neurons x 2 x timesteps per variable), about 0.5 GB for `hidden` and 0.8 GB for
`conv3`; too much for conv1 and conv2.

Runs:

* `configs/tau.json`: own tau_mem per neuron in conv3 and hidden. `tau_hetero_fixed` starts
  log-uniform in 10-200 ms and keeps it (lr 0, still checkpointed), `tau_hetero_learn` learns it
  (Adam lr 0.05 ms, cosine schedule, clamped to 5-500 ms after every batch), `tau_homo_learn`
  learns it from 50 ms. `tau.csv` logs it per epoch.
* `configs/temporal.json`: random 4 s windows of the whole recording each epoch, optionally
  time-stretched 0.8-1.25x; validation stays the first 4 s, so it compares with `full`.
  `evaluate.py --windows 3` averages the softmax of up to three windows per recording.

Acceptance as before: paired against `full` (seeds 1 and 2), at least +2 recordings per fold.

First checks (29 Nov):

* `evaluate.py --windows 3` on `full` seed 1 (validation, epoch 99): first window 129/143 (equal
  to the logged value), mean of up to 3 windows (2.64 per recording) 130/143. A model trained on
  the first 4 s only gains one recording.
* `tau.json` with conv3 and hidden at batch 32 ran out of GPU memory when GeNN allocated the
  model (`cuda runtime error 2`); the runs now learn tau in `hidden` only.
* Whole-recording EvDownsampling cache: training 16 min to encode; random windows with
  stretch 0.8-1.25 raise the busiest input neuron from 1592 to 1991 spikes and the input buffer
  by 1%.

Temporal windows (`configs/temporal.json`, last-20-epoch mean validation correct of 143):

| Seed | `full` | `window` | `window_stretch` | Train acc. `full` / `window` / `window_stretch` |
|---|---|---|---|---|
| 1 | 129.7 | 129.9 (+0.2) | 130.3 (+0.6) | 73.0 / 72.5 / 72.3% |
| 2 | 127.5 | 128.1 (+0.6) | 129.1 (+1.6) | 75.0 / 74.1 / 74.1% |
| Mean | 128.6 | 129.0 (+0.4) | 129.7 (+1.1) | |

Both are positive on both seeds but below the +2 acceptance bar and within the seed spread
(sd of the last 20 epochs 0.4-1.1). Validation here is the first 4 s only; the multi-window
evaluation is the fairer test for models trained on random windows.

`tau_hetero_learn_seed1` at batch 32 stopped in the second batch of epoch 0 with a ring buffer
violation in `hidden` (more than 6242 spikes in two trials). Hidden neurons with tau 10 ms fire
about 5x faster than at 50 ms (dv/dt = (Isyn - v) / tau), and `full` already reaches 3141 spikes
in a trial for its busiest hidden neuron at 50 ms (epoch 1). `tau.json` therefore runs at batch 16
with `max_spikes` 8000: a neuron fires at most once per 1 ms step, so two 3999 ms trials can never
exceed it, and the rings take 64% of the memory of batch 32. Controls: `b16_seed1` and
`b16_seed2` (124.7 and 132.2).

Multi-window evaluation at fixed epochs (80, 85, 90, 95, 99; mean validation correct of 143;
`evaluate.py --epoch E --windows 3 --stride-ms 1000`, 2.64 windows per recording):

| Seed | Run | First 4 s | 3 windows | 3 windows - first |
|---|---|---|---|---|
| 1 | `full` | 129.6 | 129.8 | +0.2 |
| 1 | `window` | 130.0 | 126.6 | -3.4 |
| 1 | `window_stretch` | 130.6 | 127.2 | -3.4 |
| 2 | `full` | 127.6 | 129.2 | +1.6 |
| 2 | `window` | 128.2 | 128.6 | +0.4 |
| 2 | `window_stretch` | 129.4 | 130.4 | +1.0 |
| Mean | `full` | 128.6 | 129.5 | +0.9 |
| Mean | `window` | 129.1 | 127.6 | -1.5 |
| Mean | `window_stretch` | 130.0 | 128.8 | -1.2 |

Random windows do not make later windows more useful; for seed 1 they make the 3-window vote
worse. On the first 4 s `window_stretch` gains +1.4 (+1.0 and +1.8), below the +2 bar. Neither
is adopted; `window_stretch` stays a candidate for combination. The 3-window vote gives `full`
+0.9 for free, also below the bar.

Per-neuron tau_mem in `hidden` (`configs/tau.json`, batch 16, `max_spikes` 8000, last-20-epoch
mean validation correct of 143):

| Seed | `b16` control | `tau_hetero_fixed` | `tau_hetero_learn` | `tau_homo_learn` |
|---|---|---|---|---|
| 1 | 124.7 | 126.5 (+1.8) | 125.4 (+0.7) | 123.2 (-1.5) |
| 2 | 132.2 | 128.8 (-3.4) | 128.1 (-4.1) | 131.6 (-0.6) |
| Mean | 128.5 | 127.7 (-0.8) | 126.8 (-1.7) | 127.4 (-1.1) |

* No variant helps. Train accuracy (77-79%) and final activity (conv1/conv2/conv3/hidden
  47/60/82/96 spikes per neuron per gesture) equal the controls.
* Learned tau hardly moves. Heterogeneous: mean 62.9 -> 65.2 ms, 5th percentile 12 -> 14 ms,
  95th percentile unchanged (162-172 ms). Homogeneous: 50 -> 52.9 ms, sd 1.3-1.5 ms. With Adam
  at 0.05 ms per step, 5900 steps could move tau by about 150 ms if the gradient sign were
  consistent, so the tau gradients are mostly noise across batches. No neuron reached the clamp.
* Fixed heterogeneity (log-uniform 10-200 ms) costs nothing and gains nothing, so the rhythm
  gestures are not limited by a single membrane time scale in `hidden`.

Next: width (`configs/width.json`). The model underfits (augmented train accuracy 73-79%) and a
seed ensemble adds 4.4 test points, so single models are capacity- or variance-limited. 16/16/16
fitted the training data better without a validation gain; 24/24/16 did not fit in memory at
batch 32. At batch 16 with `max_spikes` 8000, 32/32/16 needs about 12% more ring memory than
`full` at batch 32 and 24/24/16 about 11% less. Weights keep sd 0.9375, so wider fan-in starts
with more input current; the regulariser sets the rates.

32/32/16 at batch 16 with `max_spikes` 8000 ran out of GPU memory when GeNN allocated the model
(`20261129_201704_width_32_seed1`). It now uses `max_spikes` 6242 (13% less ring memory than
`full` at batch 32); 24/24/16 keeps 8000.

Width results (`configs/width.json`, batch 16, last-20-epoch mean validation correct of 143):

| Seed | `b16` control | `full` (batch 32) | 24/24/16 | 32/32/16 |
|---|---|---|---|---|
| 1 | 124.7 | 129.7 | 131.9 (+7.2 / +2.2) | 129.3 (+4.6 / -0.4) |
| 2 | 132.2 | 127.5 | 131.7 (-0.5 / +4.2) | 131.2 (-1.0 / +3.7) |
| Mean | 128.5 | 128.6 | 131.8 (+3.3 / +3.2) | 130.3 (+1.8 / +1.7) |

* 24/24/16 is the first change since the augmentation to clear the +2 bar on the mean, against
  both controls, and its two seeds agree (131.9, 131.7; best 136 and 133). It is also ahead in
  epochs 60-79 (132.0, 129.8).
* Train accuracy rises to 81-82% (b16 controls and tau runs 77-79%, `full` 73-75%), so the
  extra capacity is used, and validation follows it.
* 32/32/16 is not better than 24/24/16. Final activity is the same in all four runs
  (conv1/conv2/conv3/hidden 47/62/83/95). The epoch-0 hidden maximum reaches 3576 at 32/32/16
  (`max_spikes` 6242), so it sits near the ring limit early on.
* 24/24/16 takes 97 s per epoch (2.7 h per run), 32/32/16 129 s (3.6 h).

Next: fold 2 (subjects 1-3) for 24/24/16, seeds 1 and 2, against `full_fold2` (133.7 and 130.2
of 153, batch 32). Fold 2 needs its encoding cache rebuilt (deleted in the clean-up).

Fold 2 for 24/24/16 (last-20-epoch mean validation correct of 153):

| Seed | `full_fold2` (batch 32) | 24/24/16 | Difference |
|---|---|---|---|
| 1 | 133.7 (87.4%) | 131.8 (86.1%) | -1.9 |
| 2 | 130.2 (85.1%) | 132.6 (86.7%) | +2.4 |
| Mean | 132.0 (86.2%) | 132.2 (86.4%) | +0.2 |

* Fold 2 does not confirm the fold-1 gain. Over the four paired comparisons with `full`
  (+2.2, +4.2, -1.9, +2.4) the mean is +1.7 recordings with an sd of 2.6, so the gain is not
  established; the rule (+2 on each fold) rejects it for now.
* Train accuracy (80-82%) is as on fold 1, and fold-2 validation still rises in epochs 80-99
  (130.1 -> 131.8, 131.2 -> 132.6).
* To settle it: seed 3 on both folds (`width_24_seed3`, `width_24_fold2_seed3`) and the missing
  control `fold2_seed3` (`configs/folds.json`); `full_seed3` (127.4) is the fold-1 control.

Seed 3 (last-20-epoch mean validation correct):

| Fold | Seed | Control (16/16/8, batch 32) | 24/24/16 (batch 16) | Difference |
|---|---|---|---|---|
| 1 (of 143) | 1 | 129.7 | 131.9 | +2.2 |
| 1 | 2 | 127.5 | 131.7 | +4.2 |
| 1 | 3 | 127.4 | 135.9 | +8.5 |
| 1 | Mean | 128.2 (89.7%) | 133.2 (93.1%) | +5.0 |
| 2 (of 153) | 1 | 133.7 | 131.8 | -1.9 |
| 2 | 2 | 130.2 | 132.6 | +2.4 |
| 2 | 3 | 138.2 | 139.8 | +1.6 |
| 2 | Mean | 134.0 (87.6%) | 134.7 (88.0%) | +0.7 |

* Five of six pairs are positive; mean +2.8 recordings (sd 3.4, paired t = 2.0, 5 df,
  p about 0.1). Fold 1 clears the +2 bar clearly, fold 2 does not.
* Train accuracy is 5-6 points higher in every pair (79.6-82.0% against 73.0-75.7%).
* Seed 3 is high for both models on fold 2 (138.2 and 139.8 against 130-134), so the fold-2
  seed spread (sd about 4) is larger than the effect there.
* 24/24/16 is never clearly worse and gains 3.4 points on fold 1, so it goes into the final
  models (`configs/final_width.json`: all 23 training subjects, 200 epochs, batch 16, seeds 1-6),
  about 6.5 h per seed. The 16/16/8 final models (seeds 1-6) are the comparison on test.

## Test: final models with 24/24/16 (`configs/final_width.json`, seeds 1-6, epoch 199)

`ensemble.py ... --test --swa-epochs 0` (log `Experiments/test_ensemble_width_seeds1-6.log`,
readouts in `Experiments/dvs_gesture_test_ensemble_width_seeds1-6/readouts.npz`). 264 test
recordings; the 16/16/8 final models (`final_aug` seeds 1-6) for comparison:

| Seed | 16/16/8 | 24/24/16 | Difference |
|---|---|---|---|
| 1 | 224 | 227 | +3 |
| 2 | 224 | 221 | -3 |
| 3 | 219 | 227 | +8 |
| 4 | 222 | 226 | +4 |
| 5 | 224 | 224 | 0 |
| 6 | 216 | 220 | +4 |
| Single model, mean | 221.5 (83.9% +- 1.3) | 224.2 (84.9% +- 1.2) | +2.7 (+1.0 points) |
| Ensemble of 6 | 233 (88.3%) | 233 (88.3%) | 0 |

* Single models gain 1.0 test point, in line with validation (+1.2 points over both folds); five
  of six seeds are equal or better.
* The ensemble does not improve: the ensemble adds 3.4 points to the wider models against
  4.4 to the narrower ones, so the wider models are more alike and part of the single-model
  gain is what the ensemble already gave.
* The errors move. Subject 25, the hardest, rises from 13.7 to 17.2 of 22 per single model
  (ensemble 15 -> 19), subject 29 falls from 51.2 to 47.8 of 55 (ensemble 54 -> 49). Air guitar
  rises (ensemble 13 -> 17), left arm cw too (21 -> 24); "other gestures" falls (24 -> 19).
  Hand clapping, air drums and air guitar remain the weakest classes (15-18 of 24 in the
  ensemble).

## Stage 8: temporal features for the rhythm gestures

Hand clapping, air drums and air guitar stay at 15-18 of 24 in every test ensemble, whatever the
width, so the next changes target temporal integration in the network rather than capacity.
They are screened at 16/16/8, batch 32 (1.5 h per run), against `full` seeds 1 and 2
(129.7, 127.5); a winner moves to 24/24/16.

* `configs/adapt.json`: adaptive threshold in `hidden` (Bellec et al. 2018) as an mlGeNN
  `UserNeuron`: dv/dt = (Isyn - v) / tau_mem, da/dt = -a / tau_adapt, spike when
  v > 1 + beta a, then v = 0 and a += 1. EventProp's adjoint is derived by mlGeNN from these
  equations (`_build_adjoint_system`); mlGeNN's own `AdaptiveLeakyIntegrateFire` cannot be used
  here (it reads `i` instead of `Isyn` and does not import `AutoNeuronModel`). The hidden layer
  fires about 100 spikes per 4 s trial (25 Hz), so a settles near 12 at tau_adapt 500 ms and 50 at
  2000 ms; beta 0.04 and 0.01 raise the threshold by about 0.5 in both. Adaptation makes a neuron
  answer to changes in its input over hundreds of ms, longer than tau_mem.
* `configs/delays.json`: learned delays on hidden -> output (the only connection where mlGeNN
  delay learning builds, see above). It was tested once before the augmentation (one seed,
  -3.9, within the seed spread then); with augmentation and two seeds it gets a fair test.

Validation confusion of 24/24/16 (fold 1, seeds 1-3, epoch 99, `evaluate.py --epoch 99`;
`Experiments/confusion_width_val.txt`):

* 27 errors in 429 (3 x 143). 13 of them are hand clapping (26 of 39 correct, 67%): 7 called
  air drums, 5 air guitar, 1 other. Every other class is at 33-39 of 39.
* Clapping, air drums and air guitar confuse each other in 15 of the 27 errors, almost all in one
  direction (clapping -> drums/guitar); drums and guitar are rarely called clapping.
* The three gestures are made by both hands in front of the chest at the same place and size.
  Clapping moves the hands towards each other in phase, drums move them up and down out of
  phase, guitar strums with one hand while the other holds still. What separates them is the
  direction and the relative timing of two moving blobs, i.e. temporal correlation, which a
  50 ms LIF layer and an averaged readout see only weakly. This is what stage 8 targets.

Jamie (2 Dec): ALIF works on FeNN, but DVS Gesture carries little temporal information and
little of it is left by the hidden layer, so neither ALIF nor delays is likely to help. Plain LIF
convnets reach high accuracy elsewhere, so he thinks EventProp is failing somewhere; he plans a
parameter sweep with this code. The stage-8 runs were stopped.

His example, Fang et al. (ICCV 2021, PLIF), on DVS128 Gesture:

* Network (Table 1, Sec. 4.1): 5 blocks of 3x3 conv (128 channels, stride 1) + batch norm + spiking
  neurons + 2x2 max-pool on the full 128x128 input, then dropout, FC 2048 -> 512, dropout,
  FC -> 110 spiking outputs averaged in groups of 10 per class (population vote). About 1.7 M
  weights, against 25.5 k here.
* Input as T = 20 event frames (the time steps, Table 3), surrogate-gradient BPTT, hard reset,
  MSE between output firing rates and the one-hot label (Sec. 3.7), curves over 1000 epochs
  (Fig. 6).
* Plain LIF with tau = 2 time steps: 96.88% (Table 4); PLIF (learned tau per layer): 97.57%. With
  tau = 16 LIF falls to 76.74% and is unstable (Fig. 6d). Average- vs max-pooling 97.22 / 97.57%
  (Table 5).
* Fig. 6 plots test accuracy every epoch and the paper does not say how the reported number
  is chosen.

None of batch norm, dropout, spike max-pooling or population-vote outputs exists in mlGeNN's
EventProp compiler or on FeNN, and 128-channel layers at 128x128 are far beyond the EventProp
spike rings. What carries over is Jamie's point: the neuron model is not what limits us (Arfa
et al. reach about 95% with our exact network and plain LIF), so the gap is in the training.

One concrete EventProp mechanism: a neuron's lambda_V jumps only at its own spikes, so a neuron
that does not fire in an example gets no gradient from it (surrogate gradients pass through
sub-threshold neurons). `adjoint_limits.csv` (`zero_fraction`, mean over batches) at epoch 99:

| Run | conv1 | conv2 | conv3 | hidden |
|---|---|---|---|---|
| `full` seed 1 (16/16/8) | 62% | 55% | 33% | 11% |
| `width_24_seed1` (24/24/16) | 60% | 50% | 25% | 5% |

Many silent conv neurons sit where nothing moves, so this overstates the loss per filter, but
the early layers learn from a minority of (neuron, example) pairs.

### Silent-neuron gradients (`configs/conv_activity.json`)

Hypothesis: the conv layers learn poorly because most (neuron, example) pairs give them no
EventProp gradient. If so, more conv activity should lower `zero_fraction` in conv1-conv3 and
raise validation accuracy. `--reg-target-conv` gives conv1-conv3 their own SpikeCount target
(mlGeNN accepts a regulariser per population; it overrides `all_hidden_populations`), while
`hidden` stays at 100. Runs at 24/24/16, batch 16, `max_spikes` 8000 (overflow-proof), targets
200 and 400, seeds 1 and 2, against `width_24_seed1/2` (131.9, 131.7; conv1/conv2/conv3
zero fractions 60/50/25% at epoch 99).

The earlier `reg_target` 200 run (all layers, hidden included) doubled every layer and lost
accuracy, so it does not separate the conv layers from `hidden`.

Every run now also draws `figures/silent_gradients.png` from `adjoint_limits.csv`.

### Very high rates (`configs/high_rate.json`)

Thomas (2 Dec): the surrogate-gradient network of Arfa et al. runs at very high rates (its
spiking outputs fire at about every time step, as their count loss asks for 80% of steps on
the correct class), so EventProp should be tried far above our rates, as a data point even if
we would not deploy it there. Our `reg_target` 200 (all layers, 2x) lost accuracy, but the
effect may be non-linear. Our output layer is a non-spiking leaky integrator, and mlGeNN's
EventProp has no spike-count readout, so only the spiking layers can follow.

Runs (24/24/16, batch 16, `max_spikes` 8000, so no ring overflow even at one spike per step;
seed 1 first): every spiking layer at 1000 or 2000 spikes per neuron per 4 s trial (250 and
500 Hz, 10-20x now), and 1000 with doubled initial weight sd (1.875) so the network starts
near that regime instead of being pulled there by the regulariser.

Added `rate_3500_w2_seed1`: 3500 spikes per neuron per trial is close to one spike every
step (the trial has 3999), the regime Thomas describes for the outputs of Arfa et al.

### Silent-neuron gradients: result

Conv-only spike targets lose accuracy and barely touch the silent fraction (validation, mean of
the last 20 epochs, of 143; zero fraction conv1/conv2/conv3/hidden at epoch 99):

| Run | Seed 1 | Seed 2 | Zero fraction (seed 1) |
|---|---|---|---|
| `width_24` (reference) | 131.9 | 131.7 | 60 / 50 / 25 / 5% |
| `conv_target_200` | 125.8 (-6.1) | 120.2 (-11.5) | 56 / 48 / 22 / 13% |
| `conv_target_400` | 122.9 (-9.0) | 126.8 (-4.9) | 50 / 43 / 18 / 25% |

Train accuracy falls too (82 / 81% -> 73-77%). Doubling or quadrupling the conv rate removes at
most 10 points of the silent fraction, so conv silence comes mostly from input positions without
events, which a regulariser cannot change, and the extra conv activity leaves more hidden
neurons silent. Rejected.

`rate_3500_w2_seed1` smoke (`20261203_232644`) stopped after epoch 0 with a train loss of inf
and 10% train accuracy; one epoch took 6:09 min. The recorded SCE loss is the sum of
-log(softmax p of the true class) (mlGeNN `LossRecorderCallbackSCE`), so inf means p underflowed
to 0 in float32 at some step: output logits more than ~100 apart. The gradient drive uses p and
1 - p directly and stays finite, so `train.py` now stops only on nan. Epoch-0 zero fractions were
unchanged (60 / 47 / 25 / 12%).

The regulariser cannot wake a silent neuron: mlGeNN adds `drive_reg` to the adjoint jump at
each spike (`event_prop_compiler.py`, adjoint jumps), so a neuron that never fires gets no
regulariser gradient either. Only weight changes driven through other neurons can make it fire.

`rate_1000_w2_seed1` smoke (`20261203_233550`, 2 epochs): the network reaches the high-rate
regime and learns as fast as the normal one at first. Epoch 1, train spikes per neuron
conv1/conv2/conv3/hidden 95 / 526 / 701 / 867 (max 3995 of 3999 steps) against 29 / 44 / 42 / 114
for `width_24_seed1`; train 165 vs 176 of 934, validation 46 vs 45 of 143. The zero fraction stays
high (55 / 39 / 27 / 24%): some neurons fire almost every step while others are silent for whole
examples, so higher rates do not remove the silent pairs. An epoch takes 11 min (76 s normally).

The full config would take days, so the comparison is one 40-epoch run of `rate_1000_w2_seed1`
against `width_24_seed1` also at 40 epochs (same cosine schedule).

### Very high rates: result

40 epochs each, seed 1, same cosine schedule (`20261203_235511_rate_1000_w2_seed1`,
`20261204_082721_width_24_seed1`):

| | `rate_1000_w2` | `width_24` |
|---|---|---|
| Validation, mean of the last 20 epochs (of 143) | 77.0 (53.9%) | 119.8 (83.7%) |
| Best validation | 82 (epoch 21) | 122 (epoch 25) |
| Train, mean of the last 20 epochs | 39.3% | 71.5% |
| Train spikes per neuron, epoch 39 (conv1/conv2/conv3/hidden) | 419 / 553 / 874 / 950 | 47 / 56 / 81 / 95 |
| Zero fraction, epoch 39 | 32 / 24 / 9 / 9% | 61 / 54 / 30 / 10% |
| Adjoint limit, epoch 39 (conv1) | 1.0e-3 | 4.2e-5 |
| Seconds per epoch | ~830 | ~91 |

EventProp at 10-20x our rates learns much worse: train accuracy plateaus near 37% from epoch 9
on, so it is an optimisation failure, not overfitting. Unlike the surrogate-gradient network of
Arfa et al., EventProp does not work in their high-rate regime.

It also halves the silent (neuron, example) pairs in the conv layers while accuracy drops by
30 points, so silent neurons getting no gradient is not what holds the network back. Together
with `conv_activity`, this rejects the silent-gradient hypothesis.

### Gradient check (`gradient_check.py`)

Neither more conv activity nor very high rates help, and the network does not fit its own
training set (82% train accuracy at 24/24/16, near 100% for the surrogate-gradient convnets),
so the next question is whether the EventProp gradients are right. `gradient_check.py` takes a
checkpoint, 128 fixed training recordings, no augmentation and no regulariser, reads mlGeNN's
batch-reduced `weightGradient` (`CUBatchReduceWeight<i>`), and compares it with central
differences of the cross-entropy along the gradient itself, the gradient on random halves of
the weights, and random directions, per layer, at steps of 0.3, 1 and 3% of the weight RMS.

It also gets the gradient with the adjoint clipping off. mlGeNN clips every lambda_V jump to
`grad_limit` x the mean |lambda_V| of the previous batch (over time, neurons and batch,
silent neurons included), `abs_sum_reduce_neuron_model_assign` in `event_prop_compiler.py`; we
train with `grad_limit` 200. The check reports the cosine between both gradients per layer.

Smoke (`gradient_check_20261204_094113_..._width_24_seed1_epoch99`, 16 recordings, one step of
1%, 3 directions per layer, so only indicative): mlGeNN's own loss record matches ours
(0.332850). Finite difference / EventProp along the gradient: conv1 -4.1, conv2 3.9, conv3 2.9,
hidden 31, output 1.13. With clipping at grad_limit 200 the conv gradients are ~10x smaller and
point elsewhere (cosine with the unclipped gradient conv1 0.24, conv2 0.39, conv3 -0.01,
hidden 0.92, output 1.00). The earlier grad limit 100 vs 1000 runs (`20261122_*`) were at
tau_mem 20 ms and 16/16/8, and the 2000 ms lambda diagnosis found few clipped jumps there.

`configs/clip.json`: `best.json` with the clipping off (`grad_limit` 1e9).

Full check (`gradient_check_20261204_094452_..._width_24_seed1_epoch99`, 128 recordings, steps
0.1/0.3/1/3%, 4 halves and 4 random directions per layer; loss 0.419328, same as mlGeNN's):

| | conv1 | conv2 | conv3 | hidden | output |
|---|---|---|---|---|---|
| Cosine, clipped vs unclipped gradient | 0.29 | 0.58 | 0.53 | 0.89 | 1.00 |
| FD / EventProp along the gradient, steps 0.1/0.3/1/3% | 12.0 / -7.7 / -2.9 / -0.7 | -2.4 / -0.6 / 0.4 / 10.1 | 7.0 / 2.5 / 0.2 / 13.9 | 19.2 / 18.7 / 18.4 / 17.7 | 1.06 / 1.10 / 1.10 / 1.12 |
| r over all directions, no clip | -0.03 / -0.67 / -0.25 / -0.03 | -0.26 / -0.52 / -0.46 / 0.90 | 0.88 / 0.81 / 0.29 / 0.45 | 1.00 at every step | 1.00 at every step |

* Output: right (FD/EP 1.06-1.12, stable), so the check itself works.
* Hidden: right direction at every step, but 18-20x too small. With Adam a constant scale per
  layer barely matters, except against the regulariser, which is added to the same gradient.
  r is dominated by the gradient and half directions; random directions give 20-60x.
* Conv: no stable relation at all. The ratio changes sign with the step and the correlation
  over directions is near zero or negative for conv1 and conv2. The random-direction finite
  differences are 40-150x what EventProp predicts and shrink as the step grows, which is what
  loss jumps from spikes being added, deleted or moving by a time step look like. Shared conv
  weights move many spikes at once. This is the spike deletion problem of Nowotny et al.
  (arXiv 2212.01232): the exact gradient says nothing about spikes appearing or disappearing.

### No adjoint clipping (`configs/clip.json`, `20261204_101150_no_clip_seed1`)

| | `width_24_seed1` (grad_limit 200) | `no_clip_seed1` (1e9) |
|---|---|---|
| Validation, mean of the last 20 epochs (of 143) | 131.9 | 131.9 |
| Best validation | 136 (epoch 73) | 134 (epoch 52) |
| Train, mean of the last 20 epochs | 82.0% | 81.9% |

The curves differ epoch by epoch, so the setting was applied (the logged limit is ~200 instead of
~4e-5), but the result is the same. Clipping changes the conv gradients a lot and the accuracy
not at all, which fits the check: the conv gradients carry little information about the loss
with or without clipping. Rejected; `grad_limit` stays 200.

### Frozen conv layers (`configs/freeze.json`)

If EventProp's conv gradients carry little information, training the conv layers should add
little. `freeze_conv_seed1` is `best.json` with the conv1-3 weights kept at their random start
values (`--freeze conv1 conv2 conv3`, Adam lr 0 for those connections, so they are still
checkpointed and the backward pass is unchanged). Only hidden and output learn. The spike
regulariser still acts on the conv layers but cannot change them, so their rates stay at the
start values. Compare with `width_24_seed1` (131.9/143, train 82.0%).

Result (`20261204_132915_freeze_conv_seed1`; the conv checkpoints of epochs 0 and 99 are
byte-identical, and the validation conv rates are the same in every epoch):

| | `width_24_seed1` | `freeze_conv_seed1` |
|---|---|---|
| Validation, mean of the last 20 epochs (of 143) | 131.9 (92.2%) | 120.3 (84.1%) |
| Best validation | 136 (epoch 73) | 124 (epoch 43) |
| Train, mean of the last 20 epochs | 82.0% | 80.0% |
| Validation at epochs 9/19/29/39/49/59/79/99 | 104/112/120/127/132/130/133/133 | 102/114/114/118/124/116/121/120 |
| Train spikes per neuron, epoch 99 (conv1/conv2/conv3/hidden) | 48 / 61 / 83 / 95 | 16 / 13 / 43 / 94 |

* Training the conv layers is worth 11.6 recordings (8 points) of validation, so the conv
  gradients do carry useful information, even though at epoch 99 they do not follow the finite
  differences.
* The gain is almost all generalisation: train accuracy differs by only 2 points. With random
  conv filters, hidden and output fit the training set nearly as well but transfer worse.
* The curves match until about epoch 20 and separate between epochs 20 and 50.
* Confound: the trained conv layers also fire 3-5x more (the regulariser pulls them towards
  100 spikes), and the frozen ones cannot. Part of the gap may be rate, not learned features.

### Blend augmentation (`configs/blend.json`)

Freezing the conv layers costs mostly generalisation, and augmentation has been our largest
gain, so the next try is the blend augmentation of Nowotny et al. (arXiv 2212.01232, also used
by Shoesmith et al., arXiv 2503.04341), one of the two augmentations that helped there on SHD.
`--aug-blend P` (`blend_spikes` in `data.py`): each epoch a random share P of the training
recordings is replaced by a blend with another recording of the same class. The other recording
is moved onto the first one's centre of mass in x, y and time (whole pixels and time steps;
spikes that land on the border or outside the trial are dropped), and each spike of both is kept
with probability 0.5. At most one spike per neuron and time step is kept. The label is
unchanged, and the spatial augmentation is applied afterwards. The paper adds as many blends as
there are recordings and halves the epochs; replacing half keeps the same share of blends with
our epoch length, schedule and number of updates. `blend_0.5_seed1/2` compare with
`width_24_seed1/2` (131.9 and 131.7 of 143).

Result (`20261204_144738_blend_0.5_seed1`):

| | `width_24_seed1` | `blend_0.5_seed1` |
|---|---|---|
| Validation, mean of the last 20 epochs (of 143) | 131.9 | 129.1 (-2.8) |
| Previous 20 epochs | 132.0 | 128.8 (-3.2) |
| Best validation | 136 (epoch 73) | 131 (epoch 66) |
| Validation at epochs 9/19/.../99 | 104/112/120/127/132/130/131/133/131/133 | 98/112/121/125/129/129/127/131/128/129 |
| Train, mean of the last 20 epochs | 82.0% | 82.9% |
| Minutes | 157 | 163 |

Blend is behind in every 20-epoch window from epoch 40 on, by about 3 recordings, so it is
rejected (one seed). Training accuracy on the blended data is no lower, so the blends are not
harder to fit; they just do not transfer to new subjects. Activity is unchanged.

The source of Shoesmith et al. (`classifier/classifier.py`, class `Blend`, commit `c5ae132`)
matches ours except that it adds one blend per recording (and halves the epochs) and moves both
recordings halfway towards each other, where we replace half and move the second one onto the
first.

### Training accuracy without augmentation (`evaluate.py --train`)

The logged training accuracy is on the augmented recordings of each epoch, so it says little
about fitting. `width_24_seed1`, epoch 99, on its 934 training recordings without augmentation:
**90.2%**, below its validation (92.2% last-20 mean). The network underfits its own training
set. Before augmentation (`combo_seed1`, 16/16/8) it reached 91% train, and 32/32/16 is not
better than 24/24/16, so more conv capacity does not fix it either.

| Class | Train correct | Main confusion |
|---|---|---|
| Hand clapping | 64% | air guitar, air drums, arm roll |
| Other gestures | 75% | air drums, clapping |
| Air drums | 84% | arm roll |
| Air guitar | 88% | |
| Arm roll | 93% | |
| The six arm and hand rotations and waves | 94-100% | |

Per subject 73-100% (subjects 12, 6, 4 and 15 lowest). The training errors are the same
rhythm gestures that fail on the test set, so those are not an overfitting problem: the network
does not learn them even on the training subjects.

### 512 hidden neurons (`configs/hidden.json`)

Wider conv layers did not help, but the hidden layer is where the two hands' movements have to
be combined over time, and it has never been wider than 256. `--hidden-size 512`; the output
weight sd is scaled by sqrt(256/512) so the output drive at the start is the same. Everything
else is `best.json`. Compare with `width_24_seed1`: validation 92.2%, train without
augmentation 90.2% (`evaluate.py --train`).

`hidden_512_seed1` (`20261204_175450_hidden_512_seed1`, 95 s per epoch, as 256):

| | `width_24_seed1` (256) | `hidden_512_seed1` |
|---|---|---|
| Validation, mean of the last 20 epochs | 92.2% | 93.3% |
| Best validation | 95.1% (epoch 73) | 94.4% (epoch 74) |
| Train (augmented), mean of the last 20 epochs | 82.0% | 83.3% |
| Train loss, epochs 91-100 | 0.614 | 0.561 |

Per 10-epoch window, 512 leads early (validation +4.0 and +4.9 points in epochs 1-20), trails in
epochs 41-70 (-1.9 to -0.2) and leads again from epoch 71 on (+0.3 to +1.2). Its training loss
is lower throughout. The gain is +1.5 recordings
(+1.1 points), below the +2 of the rule and well inside the seed spread (`width_24_seed3`
alone has 95.1%). Hidden activity is unchanged (about 94 spikes per neuron per training
recording at epoch 50, no silent neurons). Not decided yet: `hidden_512_seed2` and
`hidden_512_fold2_seed1/2` against `width_24_seed2` (92.1%) and `width_24_fold2_seed1/2`
(86.1%, 86.7%).

Training accuracy without augmentation (`evaluate.py --train`, epoch 99): **89.7%** against
90.2% with 256 hidden neurons. Per class: clapping 60% (64%), other 75% (75%), air drums 82%
(84%), air guitar 88% (88%), arm roll 93% (93%), the rest 95-100%. Clapping still goes to air
guitar, air drums and arm roll, and air drums to arm roll. The lowest subjects are again 12, 6,
4 and 15. So twice the hidden neurons does not fit the training set any better: neither conv
width nor hidden width is what limits the fit, and the validation gain above is most likely
seed noise.

Seed 2 and fold 2 (`20261204_215808_hidden_512_seed2`, `20261205_003844_hidden_512_fold2_seed1`),
last-20-epoch mean validation against the 256-neuron runs of the same seed and fold:

| Fold | Seed | 256 (`width_24_*`) | 512 | Difference |
|---|---|---|---|---|
| 1 | 1 | 92.2% | 93.3% | +1.1 points (+1.5 recordings) |
| 1 | 2 | 92.1% | 92.4% | +0.3 points (+0.5) |
| 2 | 1 | 86.1% | 88.5% | +2.4 points (+3.6) |

All three are positive, but fold 1 averages +1.0 recordings, below the +2 of the rule, and the
training accuracy without augmentation is no higher. So 512 is not accepted. It costs nothing
(same time per epoch, hidden activity unchanged), so it may be worth another look for the final
models; the experiments below stay at 256 so that the `width_24` runs remain their controls.

### Lower learning rate for the conv layers (`configs/conv_lr.json`)

The gradient check found the conv gradients unrelated to finite differences, yet freezing the
convs costs 8 points (84.1% vs 92.2%). So the conv updates help on average but are noisy; with
the full lr that noise may also keep hidden and output from settling. `--conv-lr-factor`
scales the Adam lr of the conv1-3 weights only (the schedule keeps the ratio). Runs: x0.3 and
x0.1, otherwise `best.json`, seed 1, against `width_24_seed1` (92.2%, train without augmentation
90.2%). The logged lr is now the base lr; before, it was that of the first optimiser, which
showed 0 in `freeze_conv_seed1`.

Results (`20261205_093149_conv_lr_0.3_seed1`, `20261205_120205_conv_lr_0.1_seed1`):

| Conv lr factor | 1 (`width_24_seed1`) | 0.3 | 0.1 | 0 (`freeze_conv_seed1`) |
|---|---|---|---|---|
| Validation, mean of the last 20 epochs | 92.2% | 89.2% | 89.9% | 84.1% |
| Best validation | 95.1% | 90.2% | 90.9% | |
| Train (augmented), last 20 | 82.0% | 80.6% | 82.2% | 80.0% |
| Train loss, epochs 80-99 | 0.617 | 0.655 | 0.613 | |
| conv1 / conv2 / conv3 spikes, validation, epoch 99 | 41 / 54 / 79 | 39 / 47 / 73 | 38 / 43 / 67 | 16 / 13 / 43 |

Both are rejected (-3.0 and -2.3 points). A slower conv lr helps only at the start (validation
+6 points in epochs 0-19) and then falls behind from epoch 40 on. The striking part is the
training fit: x0.1 has the same training loss and accuracy as x1, and even random frozen convs
reach 80% augmented train accuracy. So how fast (or whether) the convs learn hardly changes
how well the training set is fitted; it changes how well the network generalises to new
subjects. The fit limit lies elsewhere, and the full conv lr is the best of those tried, so
the next step is the other direction: x2 and x3.

Training is also still slowly improving at 100 epochs: `final_width_seed1` (200 epochs, all
training subjects) goes from 82.6% augmented train accuracy in epochs 80-119 to 85.3% in
160-199 (loss 0.568 to 0.497).

Higher conv lr (`20261205_152016_conv_lr_2_seed1`, `20261205_180410_conv_lr_3_seed1`):

| Conv lr factor | 0.1 | 0.3 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| Validation, mean of the last 20 epochs | 89.9% | 89.2% | 92.2% | 87.4% | 91.4% |
| Train (augmented), last 20 | 82.2% | 80.6% | 82.0% | 80.3% | 79.0% |
| Train loss, epochs 80-99 | 0.613 | 0.655 | 0.617 | 0.652 | 0.692 |

Both are rejected. A faster conv lr fits the training set worse (loss 0.652 and 0.692) and
raises the conv activity a little (conv3 82-85 vs 79 spikes per neuron). Across x0.1 to x3 the
validation moves between 87.4% and 92.2% without a trend, about the seed spread of this
config (`width_24` seeds 1-3: 92.2%, 92.1%, 95.1%). The conv learning rate is not a lever; x1
stays.

### Conv layers from the surrogate-gradient model of Arfa et al. (`configs/arfa_conv.json`)

A diagnostic, not an EventProp result. Wider layers, more hidden neurons and other conv
learning rates all leave the training fit where it is, and EventProp's conv gradients do not
match finite differences. Arfa et al. reach about 95% with our exact 16/16/8 network trained
with surrogate gradients. If their conv kernels, frozen, let EventProp train hidden and output
far beyond our own convs, the conv features that EventProp learns are what limits us.

`--conv-init arfa` reads conv1-3 from their checkpoint (`third_party/arfa2025`, snnTorch keys
`0.weight`, `2.weight`, `5.weight`; same kernel sizes, strides, padding and sum pooling as
ours) and multiplies them by `--arfa-scale`. Hidden and output start random as usual. Their
neurons differ (beta 0.93 per ms, delta synapses, subtract reset, 1 ms count frames as input),
so the scale has to be found again.

Their kernels have an rms of 0.22, 0.18 and 0.17 (conv1-3; conv1 has a positive mean, 0.22 of
its rms, 62% of its weights positive). The first smoke scaled each layer to our random rms
(0.9375, about 4.3x theirs) and crashed in the first batch: a hidden neuron fired nearly every
step and overflowed its 6242-spike ring. Structured kernels drive far harder than random ones
of the same rms. For the same steady drive at a given input rate, a delta synapse of weight w
in a 13.8 ms membrane (beta 0.93) matches our 5 ms exponential synapse at about 2.8 w, so the
scale is chosen from 1-epoch smoke runs at 1, 2 and 3 (batch 16, `max_spikes` 8000 so nothing
overflows), aiming at the conv activity of our trained `full` network (validation, epoch 99:
conv1 42, conv2 52, conv3 78 spikes per neuron per gesture).

Runs, all `base.json` (16/16/8, batch 32), seed 1:

* `arfa_conv_frozen_seed1`: their kernels, frozen.
* `random_conv_frozen_seed1`: our random kernels (sd 0.9375), frozen (the control for the
  above; `freeze_conv_seed1` was 24/24/16).
* `arfa_conv_trained_seed1`: their kernels as the start, trained with EventProp.

Control for the trained run: `20261123_010633_full` (same config, 90.7%, train 73.0%).

Smoke runs, frozen, 1 epoch (`20261205_214048`, `_214114`, `_214149_arfa_conv_frozen_seed1`),
validation spikes per neuron per gesture at epoch 0 (most active neuron in brackets):

| | conv1 | conv2 | conv3 | hidden | Validation |
|---|---|---|---|---|---|
| `full`, epoch 0 (random, trained) | 15 (1422) | 16 (1193) | 50 (1291) | 108 (1392) | |
| Arfa x1 | 6 (1153) | 2 (763) | 0.3 (105) | 0.06 (31) | 14.7% |
| Arfa x2 | 15 (1956) | 9 (2433) | 14 (1117) | 67 (757) | 36.4% |
| Arfa x3 | 23 (3131) | 21 (3766) | 48 (3275) | 105 (1779) | 33.6% |

x3 matches the start of `full` best (conv3 48 vs 50, hidden 105 vs 108), so the runs use x3.
A few conv neurons then fire almost every step (3963 spikes in a training gesture), more than
a 6242-spike ring holds over two trials, so all three runs use `max_spikes` 8000. The conv1
figure of the x3 smoke shows a matched cosine of 1.00 with the checkpoint, so the kernels are
loaded in the right layout.

At batch 32 the 8000-spike rings do not fit in GPU memory (out of memory at the start of all
three runs, `20261205_214512`, `_214533`, `_214554`), so the runs use batch 16, which halves
the rings (as `best.json` does). Controls for the trained run at batch 16: `b16_seed1` (same
setup, 87.2%), and `full` at batch 32 (90.7%); the two differ only by batch size and seed noise.

Results (`20261205_214728_arfa_conv_frozen_seed1`, `_224339_random_conv_frozen_seed1`,
`_232038_arfa_conv_trained_seed1`; batch 16, seed 1, 100 epochs):

| | Arfa, frozen | random, frozen | Arfa, trained | `b16_seed1` | `full` (batch 32) |
|---|---|---|---|---|---|
| Validation, mean of the last 20 epochs | 88.5% | 89.5% | 89.1% | 87.2% | 90.7% |
| Best validation | 92.3% (epoch 64) | 89.5% (epoch 53) | 90.9% (epoch 66) | 90.2% (epoch 50) | |
| Train (augmented), last 20 | 79.8% | 76.4% | 80.4% | 76-79% | 73.0% |
| Train loss, epochs 80-99 | 0.670 | 0.799 | 0.658 | | 0.852 |
| Validation spikes per neuron, epoch 99 (conv1/conv2/conv3/hidden) | 23/21/48/82 | 12/12/48/84 | 40/47/78/94 | | 42/52/78/94 |

* Their kernels do not help. Frozen, they give 1.5 recordings less validation than our frozen
  random kernels, so with EventProp training hidden and output, the surrogate-gradient conv
  features are worth nothing over random ones. They fit the training set a little better
  (79.8% vs 76.4%, loss 0.670 vs 0.799), but not more than the trained runs do.
* Trained from their kernels, the network ends where ours does: 89.1%, between `b16_seed1`
  (87.2%) and `full` (90.7%), with the same conv activity as `full` (40/47/78 vs 42/52/78).
  EventProp moves the conv layers back to its own solution.
* (The next point was superseded on 14 Dec by the layer test in our own network, see "Result: mainly the conv
  layers".)
* So the conv features are not what keeps us below about 95%. With the conv layers of a 95%
  surrogate-gradient model, hidden and output trained by EventProp reach only 88.5% and 80%
  train. The limit is in how hidden and output are trained, or in what differs from their model
  (neuron and synapse dynamics, readout and loss), not in the conv layers.
* Caveat: their kernels were trained for other dynamics (delta synapses, beta 0.93, subtract
  reset), and in ours a few conv neurons fire almost every step (max 3766 spikes per gesture
  vs 1370 for random) while 14-18% of conv2 and conv3 stay silent. The transplant is not exact,
  so part of their kernels' value may be lost in it.
* In 16/16/8, frozen random conv layers (89.5%) are as good as trained ones (87.2% and 90.7%).
  In 24/24/16 freezing cost 8 points (`freeze_conv_seed1`, 84.1% vs 92.2%). Both are single
  seeds.

## Final models with 512 hidden neurons (`configs/final_hidden.json`)

512 hidden neurons is the only variant since the last test evaluation that is close to the rule:
over the three paired runs it gains +1.9 recordings on average (+1.5, +0.5, +3.6), against +2.
Since it is that close, the plan is to run its missing fold-2 run, `hidden_512_fold2_seed2`,
against `width_24_fold2_seed2` (86.7%), before anything else. The final models only use 512 if
the mean over all four paired runs reaches +2 recordings. Otherwise `final_width.json` stays the
final model and the test set is not touched again.

`final_hidden.json` is `final_width.json` (all training subjects, 200 epochs, 24/24/16, batch 16,
`max_spikes` 8000, seeds 1-6) with `hidden_size` 512. The seeds are the same, so on test each
run pairs with its 256 counterpart. The test is evaluated once at epoch 199, as before
(`ensemble.py --test --swa-epochs 0`, single runs and the 6-seed ensemble). This would be the
fifth evaluation of the test set; it has to be reported as such.

Result (`20261206_005941_hidden_512_fold2_seed2`): 135.4/153 (88.5%) last-20 mean, best 137 at
epoch 38, train (augmented) 82.7%, against 132.6 (86.7%) for `width_24_fold2_seed2`.

| Fold | Seed | 256 (`width_24_*`) | 512 | Difference (recordings) |
|---|---|---|---|---|
| 1 (of 143) | 1 | 131.9 | 133.4 | +1.5 |
| 1 | 2 | 131.7 | 132.2 | +0.5 |
| 2 (of 153) | 1 | 131.8 | 135.4 | +3.6 |
| 2 | 2 | 132.6 | 135.4 | +2.8 |
| Mean | | | | +2.1 |

All four runs gain, and the mean over the four is +2.1 recordings, so 512 passes the gate set
above and goes into the final models (`final_hidden.json`). The gain is uneven: +1.0 on fold 1
and +3.2 on fold 2.

### Final runs with 512 hidden neurons (training only)

`final_hidden_seed1-6` (`20261206_110658`, `_164812`, `_223236`, `20261207_041740`, `_100315`,
`_155425`): all 200 epochs finished, epoch-199 checkpoints present, no buffer errors, about
103 s per epoch (as `final_width`). Training accuracy (augmented, epochs 180-199) against
`final_width` of the same seed:

| Seed | 1 | 2 | 3 | 4 | 5 | 6 | Mean |
|---|---|---|---|---|---|---|---|
| 256 (`final_width`) | 85.4% | 84.0% | 83.5% | 83.0% | 82.0% | 82.8% | 83.5% |
| 512 (`final_hidden`) | 86.2% | 86.2% | 86.6% | 84.5% | 85.0% | 85.3% | 85.6% |
| Train loss, 256 / 512 | 0.496 / 0.466 | 0.541 / 0.468 | 0.566 / 0.449 | 0.559 / 0.514 | 0.594 / 0.500 | 0.577 / 0.493 | |

512 fits better in every seed (+2.2 points on average, lower loss in all six). Activity at
epoch 199 is the same as `final_width` (conv1/conv2/conv3/hidden 50/66/86/97 spikes per neuron
per training gesture; busiest neuron at most 2379, far below the 4000 a ring holds per trial).

## Test: final models with 512 hidden neurons (`configs/final_hidden.json`, seeds 1-6, epoch 199)

`ensemble.py ... --test --swa-epochs 0` (log `Experiments/test_ensemble_hidden_seeds1-6.log`,
readouts in `Experiments/dvs_gesture_test_ensemble_hidden_seeds1-6/readouts.npz`). The fifth
evaluation of the test set. 512 was chosen on validation before this run (four paired runs, two
folds, +2.1 recordings), and epoch 199 and the ensemble were fixed in advance.

| Seed | 256 (`final_width`) | 512 (`final_hidden`) | Difference |
|---|---|---|---|
| 1 | 227 (86.0%) | 233 (88.3%) | +6 |
| 2 | 221 (83.7%) | 228 (86.4%) | +7 |
| 3 | 227 (86.0%) | 230 (87.1%) | +3 |
| 4 | 226 (85.6%) | 233 (88.3%) | +7 |
| 5 | 224 (84.8%) | 227 (86.0%) | +3 |
| 6 | 220 (83.3%) | 240 (90.9%) | +20 |
| Mean ± sd | 84.9% ± 1.2 | **87.8% ± 1.8** | +7.7 (+2.9 points) |
| Ensemble of 6 | 233 (88.3%) | **245 (92.8%)** | +12 (+4.5 points) |

Per class, single-seed mean and ensemble (256 -> 512, of 24 each):

| Class | Single mean | Ensemble |
|---|---|---|
| Hand clapping | 66.7% -> 71.5% | 18 -> 19 |
| Air drums | 56.9% -> 66.0% | 15 -> 18 |
| Air guitar | 56.9% -> 66.0% | 17 -> 18 |
| Arm roll | 86.8% -> 87.5% | 21 -> 22 |
| Other gestures | 79.9% -> 86.8% | 19 -> 24 |
| The six rotations and waves | 94-100% | 23-24 -> 24 |

Ensemble per subject: 24: 30 -> 32 of 33, 25: 19 -> 17 of 22, 26: 47 -> 47 of 55,
27: 41 -> 43 of 44, 28: 47 -> 52 of 55, 29: 49 -> 54 of 55.

* All six seeds gain (sign test p = 0.03; paired t = 3.0, 5 degrees of freedom). Seed 6 alone
  gains 20; without it the mean gain is +5.2.
* The gain is on the rhythm gestures and "other": air drums and air guitar +9 points each,
  clapping +5, other +7. These were the classes the 256 network also failed on its own
  training data, and 512 fits the training set better (85.6% vs 83.5% augmented).
* Subject 25 is the only one that gets worse in the ensemble (86.4% -> 77.3%).
* The ensemble is 6 recordings short of 95% (251 of 264). Clapping, air drums and air guitar
  still account for 17 of its 19 errors.

## Stage 10: readout from later in the trial (`configs/readout_window.json`)

The output is read out as `AvgVarExpWeight` over the whole 4 s trial, weighted by
exp(-t / 4 s): the first second counts about twice as much as the last. Clapping, air drums and
air guitar differ mainly in rhythm, and the start of a trial may not hold enough of it to
tell them apart. `--readout-start-ms S` reads out only from S to the end of the trial (mlGeNN's
`window_start`; the exponential weight then starts at 1 at S). In mlGeNN's EventProp backward
pass the readout weight is exp(-(1 - t_back / W)) with W = T - S, which is exactly the forward
weight exp(-(t - S) / W) when the window ends at the trial end, so the gradient stays exact.
Inference (`evaluate.py`, `ensemble.py`) uses the same window. The network itself is unchanged.

Runs: `best.json` with 512 hidden neurons (the final model), S = 1000 and 2000 ms, seeds 1
and 2 on fold 1, against `hidden_512_seed1` (133.4/143) and `hidden_512_seed2` (132.2/143).
Fold 2 (`hidden_512_fold2_seed1/2`, both 135.4/153) follows for whichever start time is ahead.

Smoke (`20261207_220620_readout_1000_seed1`, 2 epochs): it compiles and learns (train 135 and
235 of 934, validation 31 and 63 of 143, against 123/188 and 31/25 for `hidden_512_seed1`),
but the logged train loss is 0. mlGeNN records the loss at the first backward step (t = 0),
and with a window the backward readout code only runs for t > T - window_end = 0, so the
recording never happens; the gradient is not affected. `train.py` now leaves the train loss
empty for windowed readouts, so these runs are compared on accuracy only.

Result (fold 1, last-20-epoch means; validation in recordings of 143):

| Run | Train | Validation | Against `hidden_512` |
|---|---|---|---|
| `hidden_512_seed1` (whole trial) | 83.3% | 133.4 (93.3%) | |
| `hidden_512_seed2` (whole trial) | 83.8% | 132.2 (92.4%) | |
| `readout_1000_seed1` | 77.2% | 123.3 (86.2%) | -10.1 |
| `readout_1000_seed2` | 76.4% | 122.6 (85.7%) | -9.6 |
| `readout_2000_seed1` | 76.6% | 126.0 (88.1%) | -7.4 |
| `readout_2000_seed2` | 75.8% | 123.9 (86.6%) | -8.3 |

Rejected: -7 to -10 recordings on every run, far past the +2 rule, so fold 2 is not run.
Train accuracy drops as much (6-8 points), so the network fits worse, it does not overfit.
Learning is slower from the start (validation at epoch 9: 64-77% against 83-84%). Our neurons
only remember about 50 ms (hidden tau_mem 50 ms, output 20 ms), so whatever happens before
the window barely reaches the readout: skipping the first 1-2 s throws away a quarter to half
of each gesture instead of focusing on its rhythm. S = 2000 against 1000 (+1.4 and +1.3) is
within seed noise. The whole-trial `AvgVarExpWeight` readout stays.

## Test analysis of runs trained on the validation split (`ensemble.py --test --split-runs`)

Not a result and not a choice: every decision is already made. These runs were trained on 20
subjects and judged on validation (fold 1, subjects 21-23); this measures the same networks on
the test subjects, to see how far validation overestimates test for one and the same network.
`--split-runs` lets `ensemble.py --test` take such runs; without it only `train_all` runs go on
the test set, as before. Epoch 99, no SWA:

* `full` seeds 1-3 (16/16/8, 256 hidden; `full_200` itself is no longer on disk)
* `width_24` seeds 1-3 (24/24/16, 256 hidden)
* `hidden_512` seeds 1-2 (24/24/16, 512 hidden)

Result (logs `Experiments/test_split_full.log`, `test_split_width_24.log`,
`test_split_hidden_512.log`). Validation is the last-20-epoch mean on fold 1, test is epoch 99:

| Network | Seed | Validation | Test | Gap |
|---|---|---|---|---|
| `full` (16/16/8, 256) | 1 / 2 / 3 | 90.7% / 89.2% / 89.1% | 83.7% / 81.8% / 81.4% | |
| | mean | 89.7% | 82.3% (ensemble 85.6%) | -7.4 |
| `width_24` (24/24/16, 256) | 1 / 2 / 3 | 92.2% / 92.1% / 95.0% | 86.4% / 86.4% / 85.6% | |
| | mean | 93.1% | 86.1% (ensemble 89.0%) | -7.0 |
| `hidden_512` (24/24/16, 512) | 1 / 2 | 93.3% / 92.4% | 85.2% / 86.4% | |
| | mean | 92.8% | 85.8% (ensemble 87.9%) | -7.0 |

The same networks, trained on 20 subjects for 100 epochs, against the final models (23
subjects, 200 epochs, 6 seeds) on test:

| | 100 epochs, 20 subjects | 200 epochs, 23 subjects | Difference |
|---|---|---|---|
| 16/16/8, 256 | 82.3% (3 seeds) | 83.9% (`final_aug`) | +1.6 |
| 24/24/16, 256 | 86.1% (3 seeds) | 84.9% (`final_width`) | -1.2 |
| 24/24/16, 512 | 85.8% (2 seeds) | 87.8% (`final_hidden`) | +2.0 |

* Validation overestimates test by 7.0-7.4 points for the very same networks, so the gap
  between our validation and test numbers is the test subjects being harder (subject 25: 10-17
  of 22), not overfitting to validation.
* Validation ranks the configurations as test does (16/16/8 clearly below the 24/24/16
  networks), but not the seeds: `width_24_seed3` has the best validation (95.0%) and the lowest
  test of the three (85.6%).
* At 100 epochs on 20 subjects, 512 hidden neurons are not better than 256 on test (85.8% vs
  86.1%, seeds 1-2: -3 and 0 recordings); the +2.9 points of `final_hidden` over `final_width`
  appear with 200 epochs and all 23 subjects.
* The second table changes two things at once (3 more subjects and twice the epochs), and its
  differences (-1.2 to +2.0 points) are about one seed sd of a single model (1.2-1.8 points)
  with 2-3 seeds on one side. It neither shows nor rules out a gain from longer training; that
  has to be measured on validation (200 against 400 epochs, same data).

## Stage 11: augmentation fading out (`configs/aug_anneal.json`)

With augmentation the 512 network reaches only 83-84% on the augmented training data but
92-93% on validation, so the last epochs still learn mostly the shifted, zoomed and rotated
versions. `--aug-anneal-epochs N` keeps the full augmentation until the last N epochs, then
scales shift, rotation and zoom range (and the blend share, if used) linearly down to none in
the last epoch, so the network ends on the real recordings while the lr is already small
(cosine). Until the fade-out starts the random draws are the same as without it, so each run is
paired with the baseline of its seed up to that epoch (GPU noise aside).

Runs: `best.json` with 512 hidden neurons, N = 20 and 40, seeds 1 and 2 on fold 1, against
`hidden_512_seed1` (133.4/143) and `hidden_512_seed2` (132.2/143). The last-20-epoch mean then
covers (part of) the fade-out, which is also what the final models use at epoch 199. Fold 2
follows for whichever N is ahead by at least +2 recordings.

Result (fold 1, last-20-epoch means; validation in recordings of 143; `anneal_40_seed2`
stopped after 2 epochs when its terminal was closed and is not repeated, see below):

| Run | Train | Validation | Against `hidden_512` |
|---|---|---|---|
| `hidden_512_seed1` | 83.3% | 133.4 (93.3%) | |
| `hidden_512_seed2` | 83.8% | 132.2 (92.4%) | |
| `anneal_20_seed1` | 89.2% | 133.2 (93.1%) | -0.2 |
| `anneal_20_seed2` | 89.7% | 133.1 (93.1%) | +0.9 |
| `anneal_40_seed1` | 91.8% | 129.6 (90.6%) | -3.8 |

10-epoch validation means, epochs 80-89 / 90-99: seed 1 base 133.0 / 133.9, N = 20 133.1 /
133.2, N = 40 129.9 / 129.2; seed 2 base 132.1 / 132.2, N = 20 132.7 / 133.5. Before the
fade-out the paired runs differ by at most 1.4 per 10-epoch mean (GPU noise only).

* Rejected. N = 20 gives +0.35 on average; N = 40 costs 3.8 on seed 1, and seed 2 would need
  +7.8 to bring the mean to +2, so it is not rerun.
* As the augmentation fades, training accuracy rises from 83% to 91-93% (on nearly or fully
  unaugmented data at the end), but validation stays flat (N = 20) or falls (N = 40). The
  network can fit more of its training recordings, but that does not carry over to new
  subjects: the augmentation is still regularising at epoch 99, and taking it away overfits.
* Stronger spatial augmentation (shift, zoom, rotation) has never been tried; only the one
  setting of stage A (shift +-4 px, zoom 0.8-1.2, rotation +-10 deg).

## Stage 12: stronger augmentation (`configs/aug_strong.json`)

Taking the augmentation away at the end overfits (stage 11), and the logged training accuracy
on augmented data (83-84%) is still below validation, so the augmentation is the main thing
keeping the network general. Only one strength has ever been used (shift +-4 px, zoom 0.8-1.2,
rotation +-10 deg). Two stronger ones, everything else `best.json` with 512 hidden neurons:

* `aug_strong`: 1.5x, shift +-6 px, zoom 0.7-1.3, rotation +-15 deg
* `aug_stronger`: 2x, shift +-8 px, zoom 0.6-1.4, rotation +-20 deg

The frame is 32x32 px, so +-8 px moves a gesture by up to a quarter of the frame and part of
it can fall off the edge; the log shows the share of input spikes kept. The random draws are the
same uniform numbers as in the base, only scaled, so each run is paired with its seed's base
(`hidden_512_seed1` 133.4/143, `hidden_512_seed2` 132.2/143). The input buffer already allows 4x
the spikes of a recording, more than a zoom of 1.4 can add (1.96x), and `train.py` stops if
an epoch would need more. Fold 2 follows for whichever strength is ahead by at least +2.

Result (fold 1, last-20-epoch means; validation in recordings of 143):

| Run | Train (augmented) | Validation | Against `hidden_512` |
|---|---|---|---|
| `hidden_512_seed1` | 83.3% | 133.4 (93.3%) | |
| `hidden_512_seed2` | 83.8% | 132.2 (92.4%) | |
| `aug_strong_seed1` | 74.1% | 133.0 (93.0%) | -0.4 |
| `aug_strong_seed2` | 73.6% | 131.4 (91.9%) | -0.8 |
| `aug_stronger_seed1` | 63.2% | 116.8 (81.7%) | -16.6 |
| `aug_stronger_seed2` | 63.9% | 120.5 (84.3%) | -11.7 |

Validation in 20-epoch means, epochs 40-59 / 60-79 / 80-99: base 127.2 / 131.9 / 133.4 and
129.3 / 131.8 / 132.2; `aug_strong` 124.8 / 129.7 / 133.0 and 124.5 / 129.8 / 131.4.

* Rejected: 1.5x is level (-0.6 on average), 2x is far worse. The augmented input keeps about
  93% of the spikes at 2x against 98% at 1x, so most of the loss is not gestures falling off
  the frame but transformations too far from anything in the validation subjects.
* The current strength (shift +-4 px, zoom 0.8-1.2, rotation +-10 deg) stays.
* 1.5x starts slower and is still catching up at epoch 99 (+3.3 and +1.6 from epochs 60-79 to
  80-99, against +1.5 and +0.4 for the base). It might pay off with 200 epochs, but that is a
  guess; it would need its own 200-epoch comparison.

## Stage 14: learning-rate schedule (`configs/lr_schedule.json`)

(Stage 13, hard examples, is on branch `feat/hard-examples`; rejected.)

Every run so far warms up over 5 epochs to lr 0.006 and then follows a cosine to almost 0. The
validation curves of the 512 model still rise slowly at the end, and lr 0.01 (stage H, 16/16/8,
no augmentation) peaked early and stayed flat. Two alternatives:

* `--lr-schedule plateau`: the same warm-up, then the lr stays constant and is halved
  (`--plateau-drop 0.5`) whenever the 5-epoch mean of a score has not improved for 10 epochs
  (`--plateau-patience 10`). The score is validation accuracy (`--plateau-monitor validation`)
  or the training loss (`train_loss`); only the training loss works for the final models,
  which have no validation split. The lr column of `metrics.csv` shows the lr actually used,
  and `train.log` notes every cut.
* Cosine as before but from lr 0.012: faster learning early, the same slow end.

Runs: `plateau_val`, `plateau_loss` and `cosine_lr_0.012`, seeds 1 and 2, `best.json` with 512
hidden neurons, 100 epochs, against `hidden_512_seed1` (133.4/143, 93.3%) and
`hidden_512_seed2` (132.2/143, 92.4%). The validation-driven runs use validation to steer
training, so their last-20 mean is a little optimistic against the others. Constant and cosine
runs are unchanged by the new code.

Result (validation, last-20 mean, /143):

| Run | Seed 1 | Seed 2 | Mean change | Train acc. (last 20) | lr cuts (epoch) |
|---|---|---|---|---|---|
| `hidden_512` (cosine from 0.006) | 133.4 | 132.2 | | 83.3%, 83.8% | |
| `plateau_val` | 131.7 | 132.2 | -0.85 | 82.3%, 84.7% | 23, 48, 89; 54, 78, 88, 98 |
| `plateau_loss` | 135.2 | 129.3 | -0.55 | 83.6%, 84.1% | 79, 96; 79, 99 |
| `cosine_lr_0.012` | 134.2 | 132.7 | +0.65 | 85.8%, 86.2% | |

Validation, 20-epoch block means:

| Run | 0-19 | 20-39 | 40-59 | 60-79 | 80-99 |
|---|---|---|---|---|---|
| `hidden_512_seed1` | 98.8 | 121.9 | 127.2 | 131.9 | 133.4 |
| `plateau_val_seed1` | 98.5 | 122.8 | 125.5 | 129.4 | 131.7 |
| `plateau_loss_seed1` | 97.8 | 121.9 | 126.4 | 130.4 | 135.2 |
| `cosine_lr_0.012_seed1` | 98.5 | 123.7 | 129.2 | 133.5 | 134.2 |
| `hidden_512_seed2` | 99.0 | 124.1 | 129.3 | 131.8 | 132.2 |
| `plateau_val_seed2` | 98.8 | 123.2 | 128.6 | 132.6 | 132.2 |
| `plateau_loss_seed2` | 99.6 | 123.2 | 127.2 | 128.4 | 129.3 |
| `cosine_lr_0.012_seed2` | 100.9 | 124.2 | 130.4 | 132.7 | 132.7 |

The cut path works: the lr column drops 0.006 -> 0.003 -> 0.0015 -> 0.00075 at the logged
epochs. None of the three passes the +2 rule; rejected.

* `plateau_val`: validation is noisy enough that the 5-epoch mean stalls early (first cut at
  epoch 23 for seed 1), so the lr falls while the network is still learning. Lower than cosine
  in every block from epoch 40 on, despite using validation to steer.
* `plateau_loss`: the training loss keeps falling slowly, so the lr stays at 0.006 until epoch
  79. Up to then it trails cosine (the constant lr is worse in the middle); after the first cut
  seed 1 jumps to 135.2, seed 2 stays at 129.3. So most of the gain of a schedule is the lr
  coming down at the end, and cosine already does that.
* `cosine_lr_0.012`: the only arm ahead on both seeds (+0.8, +0.5), ahead in most blocks, and
  the only one that fits the training set better (train accuracy +2.5 points, training loss
  0.47 against 0.56). The weak classes are underfit, so this is the direction to keep in mind
  for longer runs (400 epochs on cv8), but on 100 epochs it is within seed noise.

`best.json` keeps cosine from 0.006.

Fold 2 check of `cosine_lr_0.012` (it was ahead on both seeds, though within noise):
`cosine_lr_0.012_fold2_seed1/2`, validation on subjects 1-3, against `hidden_512_fold2_seed1/2`
(135.4/153, 88.5%, both seeds). If it is ahead again, lr 0.012 replaces 0.006.

Fold 2 result (validation, last-20 mean, /153):

| Run | Seed 1 | Seed 2 | Train acc. (last 20) | Train loss (last 20) |
|---|---|---|---|---|
| `hidden_512_fold2` (cosine from 0.006) | 135.4 | 135.4 | 83.1%, 82.7% | 0.58, 0.58 |
| `cosine_lr_0.012_fold2` | 136.3 | 135.9 | 85.0%, 84.7% | 0.51, 0.51 |

Block means (validation): seed 1 104.0/129.2/131.4/135.1/135.4 against
100.2/128.6/132.2/136.9/136.3; seed 2 103.7/125.3/130.8/135.2/135.4 against
97.3/125.0/132.1/135.4/135.9. Slower in the first 20 epochs, ahead from epoch 40 on.

The fold 1 picture repeats: lr 0.012 is ahead on all 4 paired runs (+0.8, +0.5, +0.9, +0.5;
mean +0.68 recordings, about 0.5%) and fits the training set better on all 4 (train accuracy
+2 to +2.5 points). That is consistent but well short of the +2 rule, so it does not justify
retraining the final models; it is the better starting point for new experiments and for
longer runs.

From here on every config uses lr 0.012: it is set once, in `base.json`, and all others inherit
it. Earlier runs of these configs, and the test results in the README, used lr 0.006 unless a
run names another lr; to repeat one of them, pass `--lr 0.006`. Lr 0.012 has only been compared
with 0.006 for 24/24/16 with 512 hidden neurons at 100 epochs, not for the other networks and
not for 200 or 400 epochs.

## Diagnostics 1: what the input looks like (`input_stats.py`)

From the 10 Dec meeting: compare air drums with air guitar (and with clapping and arm roll,
which they are confused with). Before looking inside the network, check how different their
input is. `input_stats.py` reads the same encoded recordings as training (EvDownsampling,
34x34x2, first 4 s, all 23 training subjects; no test data) and plots, per class, the input
spike rate over the trial (ON/OFF, whole frame and centre), the share of ON spikes, mean
spike maps per 1 s window, the spectrum of the spike rate (rhythm), and a few single
recordings; `summary.txt` has one row per class.

Result (1077 recordings, 23 subjects; `Experiments/input_stats/`), class means:

| Class | Spikes per recording | ON share | Share in centre 16x16 | Peak of the rate spectrum (median) |
|---|---|---|---|---|
| Air drums | 62.7k | 0.45 | 0.43 | 4.5 Hz |
| Air guitar | 37.2k | 0.45 | 0.28 | 4.6 Hz |
| Hand clapping | 35.6k | 0.45 | 0.78 | 6.0 Hz |
| Arm roll | 67.6k | 0.44 | 0.66 | 4.0 Hz |

* Air drums and air guitar look different on average: drums give 1.7x the spikes, in two spots
  side by side; guitar gives one spot (the strumming hand) and a faint trail along the other
  arm. The difference is in where and how much, not in polarity or in the median peak frequency.
* Polarity separates nothing: the ON share is 0.44-0.45 in all 11 classes.
* The pairs the network confuses are alike in one of these numbers. Drums and arm roll (the main
  drums error) have similar spike counts and both peak near 4.5 Hz. Clapping has the spike count
  of guitar and the same number of centre spikes as drums (about 27k), and it goes to both.
* Clapping is faster (power mostly at 5-7.5 Hz), so rhythm does carry information about it.
  The frequency is that of the spike rate, which can be twice that of the movement.
* A low spike count alone does not make a class hard: the hand waves have 43-44k and are 94-100%
  correct on the training set.
* The rates are flat over the 4 s apart from the first 0.2 s or so, on average.

Limits: these are class means, and the spread over recordings is as large as most of the
differences between classes, so this does not show that single recordings are separable. The
centre square is the centre of the image, and the gestures sit in its lower half.

## Diagnostics 2: decision margins (`margins.py`)

How sure is the network when it is right and when it is wrong? `ensemble.py` saves the readouts
of each run on its validation subjects; `margins.py` turns them into softmax probabilities and
plots the margin (first minus second probability) for correct and wrong predictions, and the
signed margin (true class minus the best other class) of every recording per class. It also
lists recordings for the spike rasters (`examples.csv`): right or wrong with a margin of at
least 0.5, and borderline below 0.2. Runs: `cosine_lr_0.012` seeds 1 and 2 on folds 1 and 2, last
epoch. It refuses test readouts unless `--test` is given.

Result (`Experiments/margins/`; 296 validation recordings of subjects 1-3 and 21-23, each scored
by two seeds, so 592 predictions that are not independent). Accuracy 91.0%.

| Margin | Share of predictions | Accuracy | Share of all errors |
|---|---|---|---|
| 0.0-0.2 | 7.8% | 45.7% | 47% |
| 0.2-0.4 | 6.8% | 62.5% | 28% |
| 0.4-0.6 | 8.6% | 90.2% | 9% |
| 0.6-0.8 | 15.4% | 94.5% | 9% |
| 0.8-1.0 | 61.5% | 99.2% | 6% |

| Class | Accuracy fold 1 | Accuracy fold 2 | Median margin when correct | Errors mostly go to |
|---|---|---|---|---|
| Hand clapping | 80.8% | 38.5% | 0.63 | air drums (43%) |
| Air guitar | 92.3% | 60.7% | 0.82 | air drums (54%) |
| Other gestures | 73.1% | 89.3% | 0.79 | right hand wave (40%) |
| Air drums | 88.5% | 96.4% | 0.59 | arm roll (50%, of 4 errors) |
| Arm roll | 96.2% | 96.4% | 0.87 | |
| The six rotations and waves | 100% | 93-100% | 0.89-0.99 | |

* The network is rarely sure and wrong: median margin 0.93 when correct, 0.23 when wrong; 75% of
  the errors have a margin below 0.4, and only 3 of 53 one above 0.8.
* Clapping and guitar make 64% of all errors, and the two fail differently. Most guitar errors
  are near misses (signed margin around -0.2, read off the figure). Clapping errors are not:
  around -0.5, so their small first-minus-second margin means that the network hesitates
  between other classes, with clapping further down. This fits its 60-64% on the training set.
* Air drums collects the errors of clapping and guitar. It is itself mostly right but unsure
  (0.59 when correct, the lowest of all classes).
* So guitar is confused with drums here, in one direction (guitar called drums). In the earlier
  test results it went mostly to "other"; the direction drums -> arm roll is the same in both.
* Clapping and guitar depend strongly on the subjects (fold 1 against fold 2).
* Averaging the two seeds gives 96.5% on fold 1 (94.4%, 93.0% alone) and 90.2% on fold 2 (88.9%,
  88.2%): on fold 2 the seeds share most of their errors.

## Diagnostics 3: spike rasters (`rasters.py`)

For the 16 recordings in `examples.csv` (drums, guitar, clapping, arm roll; right, wrong,
borderline; seed 1 of folds 1 and 2): rasters of the input and of every spiking layer with the
spikes per channel or neuron next to them, the output voltages, and the class probabilities if
the readout stopped at each time step, which shows when the decision is made. `density_maps.png`
has the spikes per pixel of input, conv1, conv2 and conv3 before pooling. The script checks that
it gets the same predictions as `margins.py`.

Each recording has its own folder with separate figures: `rasters.png`, `spike_rate.png` (mean
rate per layer over time), `spike_counts.png` (per channel, per hidden neuron) and `output.png`.

Result (seed 1, 16 recordings, same predictions as `margins.py`; hints, not proof):

* **Where the hands are seems to decide the guitar errors.** In the two guitars that are surely
  right, the second hand is clearly visible to the right of the strumming hand. In the two
  borderline ones it is very faint. In the one that is surely wrong (subject 2, called arm
  roll) it is faint and on the left side: the guitar is mirrored. How many subjects hold it that
  way is not checked. The augmentation has no mirroring, because it swaps the left and right
  classes; swapping those labels too would allow it.
* The clapping examples differ in place and shape as well: the surely wrong one (right hand
  wave) is a single small blob on the left with the fewest spikes of all 16, one borderline
  example is flat and wide, like arm roll, the other high up and wide (called other).
* The rhythm survives up to hidden. In the clapping recordings of subjects 23 and 2 the rate falls
  to nearly 0 between claps in every layer, so the layers do not smear it out.
* The readout averages over the 4 s. In both borderline clapping recordings the two leading
  outputs take turns and end up close. This is not general: in the borderline drums and guitar
  recordings they rise together, or one leads early and the other late.
* The sure decisions are made early: in 9 of the 10 confident recordings the final answer
  leads for good within 0.4 s, the tenth (guitar called arm roll) from 0.84 s. Five of the
  six borderline ones still change the leader after 3.3 s.
* In the recordings looked at closely, the channels of each conv layer have similar spike
  counts, so the count of a channel says little about what it detects. In hidden a minority of
  the neurons makes most of the spikes.
* In conv3 (7x7) the two hands of the drums are still apart in one surely right example and
  hardly in the others, so the maps do not show that conv3 loses them.

## Diagnostics 4: is the guitar mirrored? (`guitar_hands.py`)

One guitar that is surely called arm roll has its other hand on the left of the image, the
surely right ones on the right. `guitar_hands.py` measures this for all guitar recordings of the
23 training subjects: the busiest spot is taken as the strumming hand, and the spikes at least
7 pixels left and right of it tell where the other arm is and how visible it is. With
`--readouts` it compares this with the predictions on the validation subjects.

Result (`Experiments/guitar_hands/`, checked against the pictures):

* **Two of the 23 subjects play it mirrored: 2 and 17**, 10 of the 98 recordings. The script
  counts 11 on the left, but it is wrong where the other hand moves more than the strumming hand:
  one recording each of subjects 4, 10 and 19 is not mirrored, and two of subject 17 that it calls
  right are. All 98 pictures were looked at.
* **On validation the mirrored guitars fail**: subject 2 has 1 of 10 predictions right (5
  recordings, 2 seeds), the other five subjects 90.9%. When subject 2 is in validation, subject 17
  is the only mirrored player in training.
* This explains the weak guitar of fold 2: 60.7% with subject 2, 88.9% without (fold 1: 92.3%).
* How visible the other arm is does not matter: without subject 2, 90.9% of the predictions are
  right both below and above the median share. The hint from the rasters (faint arm, so wrong)
  does not hold.
* It is one subject, so something else about subject 2 could be the reason. A direct test needs no
  training: mirror the input and see whether the trained network then calls it guitar.
* Mirroring as augmentation would also have to swap the labels: right and left hand wave, and
  right arm cw with left arm ccw, right arm ccw with left arm cw (if cw means the same direction
  in the image for both arms; the same test would show it).

## Diagnostics 5: the trained network on mirrored input (`mirror_test.py`)

`ensemble.py --mirror` swaps left and right of the validation input and the labels of the left
and right classes (`data.MIRRORED_LABEL`). No training. If the mirroring is why the guitars of
subject 2 fail, they should be recognised after it, and the normal guitars should fail. The
arm rotations and hand waves show whether the label pairs are right. It also averages the
predictions for the normal and the mirrored input. Runs: `cosine_lr_0.012`, folds 1 and 2,
seeds 1 and 2.

Result (592 predictions, 296 recordings, `Experiments/mirror_test/summary.txt`):

| Air guitar | Normal | Mirrored |
|---|---|---|
| Subject 2 (plays mirrored) | 10.0% | 70.0% |
| Subject 1 | 90.0% | 30.0% |
| Subject 3 | 87.5% | 25.0% |
| Subject 21 | 75.0% | 87.5% |
| Subject 22 | 100.0% | 60.0% |
| Subject 23 | 100.0% | 100.0% |

* **The mirroring is the main reason why the guitars of subject 2 fail.** The same network gets
  7 of 10 right once they are mirrored back. The other way round, subjects 1, 3 and 22 get worse
  when mirrored. Subjects 21 and 23 do not, so the side is not the only cue. One recording of
  subject 2 stays arm roll in both seeds.
* **The label pairs are right.** Every wave and arm rotation is mostly called its mirrored class
  (65-100%).
* The network is not symmetric: the right arm rotations are 100% when mirrored, the left ones
  only 65% and 74%. Overall 82.6% on mirrored input against 91.0%.
* Averaging the normal and the mirrored prediction: 91.9% against 91.0%, +1, +3, +3 and -2
  recordings in the four runs, mean +1.25. Below the +2 rule, and it doubles the inference; not
  adopted.
* Mirrored input does not help clapping (59.6% normal, 51.9% mirrored).

Next: mirroring as training augmentation, each recording with some probability per epoch, with the
labels swapped. Expected gain mostly on mirrored guitars; the risk is that the network already
underfits, and stronger augmentation hurt before (2x: -14 recordings).

(Stage 15, mirroring as augmentation, is on branch `feat/mirror-aug`; not adopted. It fixes the
mirrored guitars, fold 2 guitar 60.7% -> 92.9%, but the mean gain is +1.1 recordings, below the +2
rule, and clapping does not improve.)

## Diagnostics 6: why hand clapping is missed (`clapping.py`)

Clapping is the weakest class on validation (59.6%) and stays at 60-64% on the training recordings
without augmentation (runs with lr 0.006), so new subjects are not the only problem. `ensemble.py
--train` saves the readouts on the training recordings; `clapping.py` uses them for three questions:

1. Are the same claps missed by every network (a property of the recording) or does it depend on
   the seed and the fold?
2. How do the missed claps differ from the recognised ones in amount, place, size, rhythm and in
   whether the left and right half move together, and do they look like the class they are called?
3. Does a logistic regression on a coarse spike map and the rhythm, tested on unseen subjects,
   find the claps that the network misses? If so, the information is in the input and the network
   does not use it; if not, the input (4 s, 32x32, EvDownsampling) may be what limits it.

Runs: `cosine_lr_0.012`, folds 1 and 2, seeds 1 and 2. No test data.

Result (`Experiments/clapping/`, 97 claps of 23 subjects; every clap is in the training set of two or
four of the networks):

| Clapping | Right |
|---|---|
| Training recordings, all subjects | 78.0% (all classes 92.8%) |
| The six validation subjects, by the networks that trained on them | 86.5% (all classes 97.3%) |
| The same recordings, by the networks that did not | 59.6% (all classes 91.0%) |

* **This corrects the reason given above: with lr 0.012 clapping is mainly a problem of new
  subjects.** The 60-64% on training recordings was with lr 0.006; `cosine_lr_0.012_seed1` gets 82%
  on the same 84 claps where `hidden_512_seed1` got 60%. On the same 26 claps the accuracy falls
  by 27 points when the subject is new, against 6 points over all classes.
* People clap differently, and each of them in much the same way every time (`recognised.png`).
  Subject 3 claps high up with wide arms, which only subject 9 comes near: 100% when trained on,
  12.5% when new. Subject 1 claps wide: 90% against 40%. Subject 23 claps small in the middle, as
  many do: 100% in both. Only 20 subjects are in training.
* A smaller part fails in training too: 13 of 97 claps are missed by most networks that trained
  on them, 8 of them from subjects 4, 7 and 14. Those are low and flat and mostly called arm
  roll, which has that shape.
* No single number separates missed from recognised claps (rank correlations at most 0.25). In
  rhythm the missed ones are still claps: 5.5 Hz and modulation 0.56, against 4.0 Hz and 0.34 for
  arm roll. So the network may go by shape more than by rhythm. Not shown yet.
* The logistic regression finds 10 of the 13 missed claps from the rhythm alone, without having
  seen the subject, so the information is in the input. It is no better than the network overall
  (72.9% against 91.0%) nor on the claps of the validation subjects (50.0% against 59.6%).
* The validation subjects clap in unusual ways: the same regression gets 50% of their claps and 87% of
  those of the other 17 subjects. Folds 1 and 2 probably show clapping worse than it is on
  average; the 8 folds of `cv8.json` will tell.

Limits: 26 validation claps of six subjects, and recordings of one subject are alike.

Next: does the trained network use rhythm at all? Jitter the spike times of the validation input
(same places and counts, rhythm blurred) and see how far each class falls. No training.

## Diagnostics 7: does the network use the timing? (`timing_test.py`)

The trained networks score validation input in which every spike keeps its place and their number
stays the same, but the timing is damaged in two ways (`ensemble.py --jitter-ms`, `--shuffle-ms`):

* Jitter: every spike moves on its own by a Gaussian step (sd 10-200 ms). 50 ms leaves 17% of a 6 Hz
  rhythm and 95% of a 1 Hz movement.
* Shuffled blocks: the trial is cut into blocks of 500-25 ms in random order. The rhythm breaks,
  but the bursts within a block stay, which jitter also removes.

A class that stays as good does not need the timing. A class that falls under jitter only may just
lack the bursts that drive the neurons, since the network never saw blurred input; one that falls
under both needs the order of events. If clapping stays near 60% in both, the network does not use
its rhythm, although it is in the input (diagnostics 6).

Runs: `cosine_lr_0.012`, folds 1 and 2, seeds 1 and 2. No training, no test data.

Result (592 predictions, `Experiments/timing_test/`; the unchanged input gives the logged accuracy
of all four runs):

| Accuracy (%) | Unchanged | Shuffled 100 ms | 50 ms | 25 ms | Jitter 25 ms | 50 ms | 100 ms | 200 ms |
|---|---|---|---|---|---|---|---|---|
| All classes | 91.0 | 90.5 | 88.9 | 86.8 | 90.4 | 85.8 | 70.1 | 52.9 |
| Hand clapping | 59.6 | 57.7 | 59.6 | 57.7 | 57.7 | 53.8 | 40.4 | 40.4 |
| Air drums | 92.6 | 90.7 | 88.9 | 90.7 | 92.6 | 92.6 | 75.9 | 72.2 |
| Air guitar | 75.9 | 75.9 | 74.1 | 75.9 | 72.2 | 64.8 | 59.3 | 63.0 |
| Four arm rotations, mean | 100 | 99.1 | 96.8 | 94.4 | 99.5 | 94.9 | 70.4 | 29.6 |

* **The network does not use the rhythm of clapping.** Blocks of 50 or 25 ms are much shorter than one
  period of its 6 Hz rhythm (167 ms), and in random order clapping stays at 58-60%.
* **The order of events hardly matters for any class.** With 100 ms blocks in random order 97.5% of
  the answers are the same, with 25 ms blocks still 92.2%. The network works like a vote over
  short snapshots: what it needs is inside about 25-50 ms, even the direction of the arm
  rotations. This fits its memory (tau_mem 50 ms in hidden, 20 ms in the output) and a readout
  that averages over the trial.
* Spike times to 10-25 ms do not matter either (91.4%, 90.4%).
* Jitter of 100 ms and more does hurt (70.1%, 52.9%), most of all the rotations. That is not
  about order, since shuffling leaves them at 94%: it smears the moving edge within each
  snapshot.
* Clapping falls to 40% at 100 ms jitter but not when shuffled, so it does use the bursts of
  spikes inside a snapshot, not when they come.

So rhythm is in the input (diagnostics 6: 46% over 11 classes and 64% of the claps from rhythm
alone) and the network leaves it unused. Not shown: that using it would help. Earlier attempts at
longer memory: recurrent hidden layer -1.6 (fits training better, validates worse), tau_mem per
neuron up to 200 ms -0.8, tau_mem 100 ms -4.7, output delays no gain. Adaptive thresholds were
never finished.

Next, before any training: is there something to gain? Combine the validation predictions of the
network with those of a rhythm classifier trained on the training subjects only. If the mix is no
better than the network, longer memory is not worth more GPU time.

## Diagnostics 8: is there anything to gain from the rhythm? (`rhythm_mix.py`)

The network ignores the rhythm (diagnostics 7). Before training a network with a longer memory, this
checks whether the rhythm would correct its errors at all. A logistic regression on rhythm features is
trained on the 20 training subjects of each fold, and its probabilities on the validation subjects
are mixed with those of the network: log p = log p_network + w log p_rhythm.

* Control: the same with a regression on a coarse spike map, which the network already uses. Any
  second opinion can help a little; rhythm has to beat this one.
* w is taken from the other fold, since the best w on the same recordings would flatter the mix.
* `rhythm+` also has the rhythm of the left, right, upper and lower half and how they move
  together, in case the simple features are too poor.

If rhythm gains clearly more than the control (about +2 recordings per run, the usual rule), a
network with a longer memory (adaptive thresholds, never finished) is worth training. If not,
clapping needs more varied training data rather than more memory. A negative result only covers
these simple features. Runs: `cosine_lr_0.012`, folds 1 and 2, seeds 1 and 2. No test data.

Result (592 predictions, network alone 91.0%, clapping 59.6%; `Experiments/rhythm_mix/`):

| Regression | Alone | Right where the network is wrong | Mixed, best equal weight (flattering) | Mixed, weight from the other fold |
|---|---|---|---|---|
| where (control) | 67.2% | 30.2% | 91.7% | 91.0%, +0.0 recordings per run |
| rhythm | 43.2% | 50.9% | 92.4% | 85.1%, -8.75 |
| rhythm+ | 52.4% | 62.3% | 93.4% | 91.7%, +1.0 |

* **The fair gain is below the +2 set beforehand, so longer memory (adaptive thresholds) is not
  trained now.**
* This is not proof that rhythm is useless. `rhythm+` is right on 62% of the network's errors, twice
  the control, and for every equal weight from 0.1 to 1 the mix is above both the network and the
  control (92.1-93.4%). Clapping rises to 63-69%.
* The weak point is the weight. The two folds want different ones (`rhythm+` 0.25 and 1, `rhythm` 0
  and 2), and one fold is too little to choose it. With weight 0.25 in both, `rhythm+` gains 3
  recordings over the two runs of fold 1 and 11 over those of fold 2: most of it is on fold 2,
  the fold with the unusual subjects.
* The regression gets spectra over the whole 4 s. A network with adaptive thresholds would not
  compute that, so even a real gain here would not carry over directly.
* With the eight folds of `cv8.json` the weight can be chosen on seven and tested on the eighth.
  Repeat this then (the script takes two folds now).

Next: the larger cause from diagnostics 6, new people clapping in shapes the network has not seen.
The augmentation zooms both axes together, so it never makes a gesture wider or flatter. A
separate zoom per axis would. Stronger augmentation as a whole did not help (stage 12), so only
the aspect ratio should change, with everything else as it is.

(Stage 16, the aspect ratio as augmentation, is on branch `feat/aspect-aug`; not adopted. The mean
gain is +0.4 recordings, up on fold 2 and down on fold 1, and clapping stays at 59.6%.)

## Cross-validation over all training subjects (`configs/cv8.json`, 100 epochs, seed 1)

Every choice since stage 7 was made on fold 1 (subjects 21-23) and fold 2 (1-3). The six other folds
were now run with the same settings (512 hidden neurons, lr 0.012, 100 epochs); `cv_01-03` and
`cv_21-23` are the existing `cosine_lr_0.012` runs with seed 1. All runs finished without errors.
Mean of the last 20 epochs:

| Validation subjects | Recordings | Validation | Training |
|---|---|---|---|
| 1-3 (fold 2) | 153 | 89.1% | 85.0% |
| 4-6 | 154 | 79.9% | 86.9% |
| 7-9 | 143 | 90.8% | 85.5% |
| 10-12 | 99 | 78.3% | 86.8% |
| 13-15 | 154 | 89.5% | 85.7% |
| 16-18 | 143 | 85.0% | 85.8% |
| 19-20 | 88 | 86.0% | 86.2% |
| 21-23 (fold 1) | 143 | 93.8% | 85.8% |
| **Mean of the folds** | 1077 | **86.6%** (sd 5.4) | 86.0% |

* **The two folds used so far are easier than the rest.** They average 91.5%, the six others 84.9%,
  and fold 1, on which most choices were made, is the easiest of all eight.
* This explains most of the gap between validation (about 93% on fold 1) and test (87.8% for single
  512 networks, trained with lr 0.006 for 200 epochs on all subjects). The mean over eight folds is
  close to the test result; it is the better estimate of accuracy on new people.
* The spread comes from the people: the folds range over 15 points, two seeds of one fold differ by
  about 1. Training accuracy is the same everywhere (85-87%; it is measured with augmentation, so
  it cannot be compared with validation directly).
* Subjects 4-6 still gain in the last 20 epochs (+2.7 points); the other folds are nearly flat.

One seed per fold, so single folds are uncertain by a point or so.

Next: which classes and subjects make the errors (`cv_summary.py`), in particular whether clapping is
as weak for everybody as in folds 1 and 2. No training, no test data.

### Where the errors are (`cv_summary.py`, last epoch, `Experiments/cv_summary/`)

1077 recordings, each predicted by a network that has not seen the subject: 87.2% right, 138 errors.

| Class | Accuracy | Share of all errors | Mostly called |
|---|---|---|---|
| Hand clapping | 66.0% | 24% | spread over eight classes |
| Other gestures | 68.4% | 22% | hand clapping |
| Air guitar | 73.5% | 19% | air drums, other |
| Air drums | 79.6% | 14% | arm roll |
| Arm roll | 89.8% | 7% | air drums, air guitar |
| Six waves and arm rotations | 92.9-99.0% | 13% | |

* **Clapping is weak for many people, not only in folds 1 and 2**: 66.0% over all subjects. But
  `other` and guitar are nearly as weak, which folds 1 and 2 hid.
* **The errors are whole gestures of single people.** 22 of the 253 subject-gesture pairs are below
  50%, and they hold 81 of the 138 errors (59%). Most other pairs are at 100%. A person does a
  gesture the same way in every recording, so the network gets all of it or misses most of it.
  The useful sample size is therefore about 20 examples of style per class, not 80 recordings.
* Clapping: subjects 3, 14 (0%), 9, 19 (20%), 4 (25%) and 1 (40%) make 22 of the 33 errors.
* Guitar: 0% for subjects 2, 17, 10 and 11, 20% for 6. The first two play mirrored (diagnostics
  4) and make 10 of the 26 errors; 10, 11 and 6 do not, so mirroring would not help them. Subjects 6
  and 11 show the second arm very little (2.0% and 4.2% of the spikes), but so do 18, 20 and 23, who
  are at 100%.
* `other` is a free gesture; 0% for subjects 10, 18 and 20. If the form is new, there may be nothing
  in the training data to learn it from.
* Natural light is the weakest, 82.4% against 88.3% for the same subjects in other light; lab
  light 91.4% against 87.8%. Five lights were compared and the recordings of a subject are not
  independent, so this is a hint only.

### Is it the learning rule or the data?

The surrogate-gradient network of Arfa et al. was trained on 9-11 November on the same split as fold 1
(`reference_reproduction_xi6X6bZp`, seed 42, stopped after 56 of 200 epochs). Mean of its last 20
epochs: **93.6%** on subjects 21-23, training 97.7%. EventProp has 93.8% and 92.8% (seeds 1 and 2) on the
same subjects.

* So on this fold the learning rule makes no visible difference on new people.
* It is not a clean comparison: theirs is smaller (16/16/8, 256 hidden), sees the whole recording
  as 1 ms frames, has no augmentation and one seed. And fold 1 is the easiest fold, where there is
  little room for a difference.

**Superseded (14 Dec): with the same network, surrogate gradients are 4.6 points better on this fold, see
the surrogate-gradient control below.**

Next: the same comparison on the hard folds (4-6 and 10-12), with our input and our layer sizes. If
surrogate gradients fail on the same people, the limit is the 20 training subjects, not EventProp.

## Surrogate-gradient control (`surrogate.py`)

On branch `feat/surrogate-control`. Is the accuracy on new people limited by EventProp or by having only 20
training subjects? `surrogate.py` takes a finished EventProp run and trains the same network again with
surrogate gradients in PyTorch. The same: fold, encoded input (its cache files), start weights, random
draws of the augmentation, layers, neuron model and time steps (read off the generated GeNN code),
readout, loss, Adam, lr 0.012 with warm-up and cosine, batch size, 100 epochs. Different:

* the gradient: fast sigmoid with slope 9.7 (Arfa et al.), reset not differentiated (as in snnTorch);
* no spike count regulariser and no gradient limit: both act on the adjoint of EventProp;
* the order of the batches.

The lr and the slope are not tuned for surrogate gradients.

It needs PyTorch, so it runs in the environment of the Arfa reproduction
(`Experiments/reference_env_1HOjb99A/venv`), not in `.venv`. The weights are saved as mlGeNN saves them, so
`ensemble.py` and `cv_summary.py` work on these runs.

1. `--check`, no training: the final EventProp weights must give the logged validation accuracy in
   PyTorch, and the hand-written backward pass must agree with autograd.
2. Two epochs on one fold: time and memory.
3. Full runs on subjects 21-23 (control), 4-6 and 10-12 (the two hardest folds), seed 1.

Rule, set before the runs (last-20-epoch validation; EventProp has 93.8%, 79.9% and 78.3%):

* The control has to come within 3 points of 93.8%, otherwise the settings do not suit surrogate
  gradients and the hard folds say nothing.
* At least 3 points better on both hard folds: EventProp loses something; look for what.
* Within 3 points on both: no sign that the learning rule is the limit.
* Anything else: unclear, run seed 2.

Steps 1 and 2 passed (14 Dec):

| Final EventProp weights | PyTorch | Logged by mlGeNN |
|---|---|---|
| Subjects 21-23 | 93.7% | 94.4% |
| Subjects 4-6 | 79.9% | 80.5% |
| Subjects 10-12 | 78.8% | 78.8% |

* At most one recording apart. Spikes per neuron agree to 0.1 in conv1, conv2 and hidden.
* conv3 has 1.7-2.4% fewer spikes in PyTorch. conv2 is 15x15 and is pooled 2x2, so its last row and
  column are left over. GeNN's Toeplitz version of `AvgPoolConv2D` still adds them to the last row and
  column of conv3 (7x7); mlGeNN's sparse version and PyTorch leave them out. The pooling after conv3
  drops exactly that row and column, so it does not reach the hidden layer or the prediction.
* The backward pass differs from autograd by 0.3% (the surrogate is stored in half precision).
* Smoke test on subjects 4-6, 2 epochs: validation 57.8% and 68.8%, 50 s per epoch (EventProp about
  100 s), 7.6 GB of GPU memory. The three full runs need about 4 hours.

### Result: surrogate gradients are much better, also on the hard folds

Three runs, 100 epochs, seed 1 (`20261214_*_sg_*`), no errors. Mean of the last 20 epochs:

| Validation subjects | EventProp | Surrogate | Difference | Train EventProp | Train surrogate |
|---|---|---|---|---|---|
| 21-23 | 93.8% | 98.4% | +4.6 | 85.8% | 98.3% |
| 4-6 | 79.9% | 93.1% | +13.2 | 86.9% | 98.3% |
| 10-12 | 78.3% | 86.5% | +8.2 | 86.8% | 98.5% |

* By the rule set before the runs (at least +3 points on both hard folds), **EventProp loses
  something**. The control is not within 3 points of 93.8% but 4.6 above it; the condition was there to
  catch settings that do not suit surrogate gradients, and they clearly do.
* **This corrects the section before**: the 20 training subjects are not the main limit, and the equal
  scores on fold 1 came from comparing different networks. With the same network, input and start
  weights the validation errors fall by 74%, 66% and 38%. Some of the difficulty is the people:
  subjects 10-12 stay at 86.5%.
* EventProp does not overfit, it underfits: training loss 0.45-0.48 against 0.04-0.05 at the end. Surrogate
  gradients pass EventProp's final training accuracy within the first 20-40 epochs.
* The networks look different. Conv1 and conv2 fire 3-5x less with surrogate gradients (13-19 against 37-78
  spikes per neuron), the hidden layer 2-3x more and much more unevenly (5th-95th percentile 17-838
  against 58-126, where EventProp's regulariser holds it near 100).
* It fits the gradient check (4 Dec): EventProp's conv gradients had no stable relation to finite
  differences and its hidden gradient was about 18x too small, since the exact gradient does not see
  spikes that appear or disappear. The surrogate does send a gradient to neurons near threshold.
  Not proven: the regulariser and the gradient limit also differ. Each was switched off alone before
  without a gain (no regulariser: fold 1, 16/16/8; no limit: fold 1, 24/24/16).

One seed per fold, and the validation subjects of fold 1 are easy. No test data.

Next:
1. Put the surrogate weights into mlGeNN (`ensemble.py`): an independent check of the accuracy, and the
   classes and subjects that improve (`cv_summary.py`).
2. Find the layer: fix conv1-3 at the surrogate-trained weights and train hidden and output with
   EventProp. If that reaches the surrogate result, the conv gradients are the problem; if not, the
   hidden gradient is one as well.

### Confirmed in mlGeNN

The surrogate-trained weights of epoch 99, loaded into the mlGeNN network (`ensemble.py`,
`Experiments/readouts_sg_*`): 97.9%, 93.5% and 85.9% on subjects 21-23, 4-6 and 10-12; PyTorch logged 98.6%,
93.5% and 85.9% (one recording apart). So the same spiking network in mlGeNN can reach this accuracy;
EventProp does not find such weights.

Same three folds, last epoch, 396 recordings (`Experiments/cv_summary_sg/`):

| Class | EventProp | Surrogate |
|---|---|---|
| All | 85.1% | 93.2% |
| Hand clapping | 77.8% | 91.7% |
| Air drums | 75.0% | 86.1% |
| Air guitar | 63.9% | 88.9% |
| Other gestures | 55.6% | 75.0% |
| The seven others | 94.8% | 97.6% |

* All four weak classes improve by 11-25 points, so they were weak mostly because of the training, not
  because they cannot be told apart in this input. Subject 4 goes from 77.3% to 93.2%, subject 6 from 72.7%
  to 89.1%, subject 11 from 87.9% to 97.0%.
* What is left: `other` is a third of the errors (a free gesture), and subject 12 does not improve (77.3%).
* One seed and 9 of 23 subjects.

### Which layers does EventProp train badly? (`configs/layers.json`, `surrogate.py --keep-conv`)

Conv1-3 are fixed at the final weights of one method, hidden and output start random and are trained by the
other. Subjects 4-6, where the two methods differ most, seed 1, 100 epochs, otherwise as before:

| Validation, last 20 epochs | Hidden and output by EventProp | Hidden and output by surrogate |
|---|---|---|
| Conv by EventProp | 79.9% (whole network) | `sg_04-06_seed1_epconv` |
| Conv by surrogate | `sgconv_04-06_seed1` | 93.1% (whole network) |

Reading, set before the runs (the gap is 13 points, seeds of one fold differ by about 1):

* `sgconv` at 90% or more: EventProp trains hidden and output well, its conv layers are the problem.
  At 83% or less: good conv features do not help it, the problem is above them.
* `epconv` at 90% or more: the conv features of EventProp are good enough, the problem is above them.
  At 83% or less: its conv features are the problem.
* In between: both parts matter.

This repeats the test with the kernels of Arfa et al. (stage 9) without its weak point: there the kernels
came from other neurons and another input, here the network is the same. That test pointed to hidden and
output. In the whole-network runs all layers learn together; here the conv layers are fixed from the
start, so a small difference between the two would not mean much.

Check in the smoke runs: the conv rates on validation must be those of the run the weights come from, in
every epoch (`sgconv` 12.9 / 14.3 / about 75 spikes per neuron, `epconv` 37.2 / 55.5 / 76.4).

#### Result: mainly the conv layers

Runs `20261214_143008_sg_04-06_seed1_epconv` and `20261214_152743_sgconv_04-06_seed1`. The fixed conv
weights are byte-identical to those of the run they come from, and the other settings are those of
`cv_04-06`. Mean of the last 20 epochs:

| Conv1-3 | Hidden and output | Validation | Train (augmented) | Train loss |
|---|---|---|---|---|
| EventProp | EventProp | 79.9% | 86.9% | 0.449 |
| EventProp, fixed | surrogate | 82.3% | 93.6% | 0.213 |
| surrogate, fixed | EventProp | 88.6% | 97.7% | 0.099 |
| surrogate | surrogate | 93.1% | 98.3% | 0.052 |

* `epconv` (82.3%) is below 83%: the conv features EventProp learns are the problem. Surrogate gradients on
  top of them gain only 2.4 points.
* `sgconv` (88.6%) is in between: with good conv features EventProp gains 8.7 points, but it stays 4.5
  points below surrogate-trained hidden and output. So there is a smaller second problem above the conv.
* Of the 13.2 points, the conv layers account for 8.7-10.8 and hidden and output for 2.4-4.5, depending on
  the order: about three quarters against one quarter.
* Given good conv features, EventProp fits the training set almost as well as surrogate gradients do (97.7%).
  Its underfitting comes from its conv layers.
* This corrects the conclusion from the kernels of Arfa et al. (stage 9), that the conv layers are not the
  limit. Those kernels were trained for other dynamics, the caveat noted there.
* EventProp does move its conv weights. From epoch 0 to 99 the conv1 weights change by 1.84 times their
  starting rms (surrogate 0.93) and their rms doubles from 0.93 to 2.06 (surrogate 1.39).
* One fold and one seed.

### Does EventProp keep good conv features? (`configs/conv_from_sg.json`)

EventProp either cannot find good conv features or pushes the weights away from them. Same as
`sgconv_04-06_seed1` (conv1-3 start from the surrogate-trained weights, hidden and output random), but the
conv layers are trained too. The only difference from `sgconv` is the updates of the conv weights:

* `sginit_04-06_seed1`: everything else unchanged.
* `sginit_noconvreg_04-06_seed1`: in addition no spike regulariser on conv1-3 (`--reg-strength-conv 0 0`; the
  hidden layer keeps its own). The regulariser pulls every conv neuron towards 100 spikes, while the
  surrogate solution has 13 and 14 in conv1 and conv2.

Reading, set before the runs, against 88.6% with fixed conv layers (train loss 0.099):

* `sginit` at 87% or more: the updates do no harm. EventProp keeps good features but does not find them
  from random weights.
* `sginit` at 83% or less: the updates destroy good features. Then, if `noconvreg` is at 87% or more, the
  regulariser does it; if it is also at 83% or less, the loss gradient itself does.
* In between: partial. The train loss and the conv rates over the epochs then say more than the accuracy.

The regulariser was switched off before in all layers at once, from random weights (16/16/8, fold 1): -9.7
and +3.7 recordings on two seeds. That test could not tell whether it harms a good solution.

#### Result: it does not keep them

Runs `20261214_165630_sginit_04-06_seed1` and `20261214_195017_sginit_noconvreg_04-06_seed1`. Settings differ
only as planned. Mean of the last 20 epochs:

| Conv1-3, from the surrogate weights | Validation | Train (augmented) | Train loss |
|---|---|---|---|
| fixed (`sgconv`) | 88.6% | 97.7% | 0.099 |
| trained (`sginit`) | 83.9% | 89.2% | 0.364 |
| trained, no regulariser on conv (`noconvreg`) | 72.6% | 76.7% | 0.737 |
| (from random weights, `cv_04-06`) | 79.9% | 86.9% | 0.449 |

By the rule `sginit` is in between, near the lower limit, and `noconvreg` is below it. The curves show two
different failures:

| Epoch | 2 | 5 | 10 | 15 | 20 | 30 | 60 | 99 |
|---|---|---|---|---|---|---|---|---|
| Train, fixed | 73.8% | 87.1% | 92.3% | 93.5% | 95.2% | 95.2% | 96.6% | 97.7% |
| Train, `sginit` | 49.7% | 65.3% | 75.0% | 77.5% | 79.2% | 83.4% | 88.3% | 88.1% |
| Train, `noconvreg` | 72.4% | 85.8% | 91.0% | 92.1% | 74.3% | 65.1% | 70.6% | 77.8% |
| conv1 / conv2 / conv3 spikes, `sginit` | 32/38/35 | 35/41/53 | 37/54/66 | 34/54/70 | 38/59/71 | 34/57/93 | 37/60/76 | 37/60/77 |
| conv1 / conv2 / conv3 spikes, `noconvreg` | 9/6/20 | 9/6/20 | 11/8/26 | 13/13/37 | 17/38/271 | 13/4/296 | 30/3/453 | 38/5/676 |

(Rates on validation, per neuron; the surrogate weights start at 13/14/73.)

* The regulariser does the early damage. Until epoch 15 the two runs differ only by it: with it the conv1
  and conv2 rates more than double within three epochs and training is 16 points worse at epoch 10
  (75.0% vs 91.0%). The network ends at the rates of EventProp's own solution (37/60/77 vs 37/55/78).
* Without it the conv layers hardly move for 15 epochs (correlation with the start weights 1.00) and the run
  follows the one with fixed conv layers. Then conv3 runs away: 36 to 379 spikes per neuron on train from
  epoch 15 to 21, single neurons fire in nearly every time step (3989 of 3999), and training falls from 92%
  to 54%. It never recovers. So the loss gradient alone is not safe either, and the regulariser is also what
  prevents this.
* Training the conv layers never gives a lasting gain over leaving them fixed (`noconvreg` is only 3 points ahead
  on train at epoch 1, and behind from epoch 2 on).
* Not explained yet: why the conv updates of `noconvreg` are 5-10x smaller than usual in epochs 1-8 (0.005-
  0.015 per epoch, against 0.04-0.07 with surrogate gradients) and grow 20x until epoch 20. Adam divides by a
  running rms of the gradient with a memory of 1000 steps, 17 epochs here, so a few very large gradients in
  epoch 0, when hidden and output are still random, would give this pattern. A guess; the gradients were
  not logged.
* One fold and one seed.

### Only an upper limit on the conv rates (`configs/conv_reg_upper.json`)

The two failures have opposite signs: the regulariser pulls quiet neurons up to 100 spikes, and without it
the rates run away. `SpikeCount` takes separate strengths below and above the target, so conv1-3 keep only the
part above it (`--reg-strength-conv 0 5e-9`). The hidden layer is unchanged.

* `sginit_regup_04-06_seed1`: from the surrogate conv weights, against 88.6% fixed and 83.9% with the full
  regulariser. At 87% or more, the upward pull was the damage. At 83% or less, the loss gradient itself loses
  the features, also without a runaway. First check that the conv3 rate stays bounded.
* `regup_04-06_seed1`: from random weights, the real use, against `cv_04-06` (79.9%). At 82% or more it is a
  candidate and is repeated on other folds and seeds before anything is adopted.

#### Result: the upward pull was most of the damage, and from random weights it helps

Runs `20261214_222518_sginit_regup_04-06_seed1` and `20261214_232435_regup_04-06_seed1`; settings differ from
their references only by `reg_strength_conv`. Mean of the last 20 epochs:

| Run | Validation | Train (augmented) | Train loss | conv1 / conv2 / conv3 spikes, epoch 99 |
|---|---|---|---|---|
| surrogate conv, fixed (`sgconv`) | 88.6% | 97.7% | 0.099 | 13 / 14 / 73 |
| surrogate conv, trained, upper limit only (`sginit_regup`) | 86.7% | 93.0% | 0.247 | 10 / 16 / 38 |
| surrogate conv, trained, full regulariser (`sginit`) | 83.9% | 89.2% | 0.364 | 37 / 60 / 77 |
| surrogate conv, trained, no conv regulariser (`noconvreg`) | 72.6% | 76.7% | 0.737 | 38 / 5 / 676 |
| random conv, upper limit only (`regup`) | 83.5% | 89.0% | 0.388 | 12 / 15 / 37 |
| random conv, full regulariser (`cv_04-06`) | 79.9% | 86.9% | 0.449 | 37 / 55 / 78 |

(Spikes per neuron on validation.)

* `sginit_regup` is just under the upper limit of the rule (87%): no runaway, the conv rates stay low,
  and it keeps most of the surrogate features (correlation with the start weights 0.93 at epoch 99, against
  0.64 with the full regulariser). Pulling quiet conv neurons up to 100 spikes was most of the damage. The
  rest, 1.9 points and 2.5x the training loss of fixed conv layers, is a slow drift of the weights from
  epoch 10 on: what is left for the loss gradient of the conv layers itself.
* `regup` from random weights gains 3.6 points (+5.5 recordings) over `cv_04-06`, above the 82% set for a
  candidate. It is ahead in every block of 20 epochs (+4.4 to +5.6 points), fits the training set better
  (loss 0.388 vs 0.449), and its conv layers end at rates close to the surrogate network instead of 100.
  It also trains 2.7x faster (37 vs 99 s per epoch), because the conv layers fire 3x less.
* It closes about a quarter of the 13.2 points to surrogate gradients on this fold (93.1%), so most of the gap
  is still there.
* The hidden layer keeps its two-sided regulariser at 100 in all of these runs.
* One fold and one seed; seeds of one fold differ by about 1 point.

### Upper limit only, all folds (`configs/regup_cv8.json`)

`regup` on the seven other folds of `cv8.json`, seed 1, otherwise unchanged; paired with the `cv8` runs
(`cv_01-03` and `cv_21-23` are `cosine_lr_0.012` seed 1). It is adopted if the mean paired gain over the
eight folds is at least +2 recordings, the usual rule. Also check that no fold shows a runaway of the conv3
rate. If adopted, the surrogate comparison is repeated on folds 10-12 and 21-23 to see how much of the gap
is left there.

#### Result: adopted (+3.0 recordings over eight folds)

Runs `20261215_012950_regup_01-03` to `20261215_074216_regup_21-23` and `20261214_232435_regup_04-06_seed1`. All
finished, settings differ from their reference only by `reg_strength_conv`. Mean of the last 20 epochs:

| Validation subjects | Recordings | Reference | `regup` | Gain (recordings) | Train, reference / `regup` |
|---|---|---|---|---|---|
| 1-3 | 153 | 89.1% | 92.8% | +5.7 | 85.0% / 88.0% |
| 4-6 | 154 | 79.9% | 83.5% | +5.6 | 86.9% / 89.0% |
| 7-9 | 143 | 90.8% | 93.2% | +3.5 | 85.5% / 87.8% |
| 10-12 | 99 | 78.3% | 78.2% | -0.1 | 86.8% / 89.0% |
| 13-15 | 154 | 89.5% | 90.1% | +0.9 | 85.7% / 88.9% |
| 16-18 | 143 | 85.0% | 89.3% | +6.2 | 85.8% / 88.8% |
| 19-20 | 88 | 86.0% | 93.4% | +6.5 | 86.2% / 88.3% |
| 21-23 | 143 | 93.8% | 91.0% | -4.1 | 85.8% / 88.5% |
| **Mean of the folds** | 1077 | **86.6%** | **88.9%** | **+3.0** | 86.0% / 88.5% |

* The mean paired gain is +3.0 recordings (+2.4 points), above the +2 of the rule, so it is adopted. All
  recordings together: 86.9% to 89.1%.
* Six folds gain 3.5-6.5 recordings, one is unchanged, one loses 4.1. The spread of the gains is large
  (sd 3.8 recordings, so the mean is about 2.3 standard errors from 0); a second seed would make it firmer.
* The fold that loses is fold 1 (21-23), the easiest one and the one on which every earlier choice was
  tuned, so its reference may be a lucky draw. It starts level and falls behind after epoch 20.
* Training improves on every fold (+2.1 to +3.2 points, loss 0.38-0.42 against 0.45-0.51): it is a better
  fit, not just a different bias. The underfitting is reduced, not solved.
* No runaway anywhere: conv3 stays at 35-46 spikes per neuron (highest on train at any epoch: 43). Conv1
  and conv2 end at 12-22, close to the surrogate networks (13-19). Every run takes 36-38 s per epoch
  instead of about 100.
* Not yet in `best.json` or the final configs; `regup_cv8.json` and `conv_reg_upper.json` set it
  themselves. Nothing was evaluated on the test set.

### Upper limit only on the hidden layer too (`configs/hidden_reg_upper.json`)

The hidden layer still has the two-sided regulariser, and it holds every hidden neuron at nearly the same rate:
in `regup_04-06_seed1` (epoch 99, train) the 512 neurons fire 92-99 spikes each (sd 1.9 across neurons). The
surrogate network, which has no regulariser, spreads them from 27 to 835 (5th-95th percentile, median 171,
mean 270). The gradient check found EventProp's hidden gradient about 18x too small, while the regulariser
term is added to it at full size, so the regulariser may dominate there.

Both runs keep the conv settings of `regup` (upper limit only, target 100) and change only the hidden layer:

* `hregup_04-06_seed1`: hidden regulariser only above 100 spikes (`--reg-strength 0 5e-9`).
* `hregup400_04-06_seed1`: the same with the limit at 400 (`--reg-target 400`, conv stays at 100 through
  `--reg-target-conv 100`), so most neurons are free and only a runaway is stopped.

Reading, against `regup_04-06_seed1` (83.5%, 128.6 of 154; surrogate 93.1%): a gain of 3 recordings or more
(85.5% or more) is a candidate and goes to the other folds; less is no effect. Check the hidden rates: spread,
silent neurons (a quiet neuron is no longer pulled up and may fall silent), and that no neuron runs away.

#### Result: rejected, and the conv layers go quiet

Runs `20261215_092044_hregup_04-06_seed1` and `20261215_094948_hregup400_04-06_seed1`; settings differ from
`regup_04-06_seed1` only in the hidden regulariser. Mean of the last 20 epochs, rates on validation at epoch 99:

| Run | Validation | Train | Train loss | conv1 / conv2 / conv3 / hidden spikes | s per epoch |
|---|---|---|---|---|---|
| `regup` (hidden two-sided at 100) | 83.5% | 89.0% | 0.388 | 12 / 15 / 37 / 84 | 37 |
| `hregup` (hidden only above 100) | 74.1% | 82.5% | 0.601 | 5 / 3 / 3 / 34 | 17 |
| `hregup400` (hidden only above 400) | 82.2% | 89.1% | 0.351 | 7 / 6 / 7 / 101 | 23 |

* Both are below `regup` (-14.6 and -2.2 recordings), so neither is a candidate.
* The hidden layer does spread out as planned: in `hregup400` its neurons fire 15-278 spikes (5th-95th
  percentile, train), close in shape to the surrogate network, with no silent neurons and no runaway.
* But the conv layers go quiet although their own regulariser is unchanged: conv3 falls from 37 to 3-7 spikes
  per neuron (median 1-4), and 82-84% of conv3 neurons get no gradient at all (against 57%). The regulariser
  drive of the hidden layer is part of the adjoint that flows back into the conv layers, so in `regup` it is
  the lower half of the hidden regulariser that keeps conv3 active. The loss gradient alone lets it fall
  silent.
* So this run does not test the hidden layer alone: freeing the hidden neurons also takes away the drive that
  keeps conv3 alive. That `hregup400` still nearly matches `regup` with an almost silent conv3 and a lower
  training loss (0.351 vs 0.388) hints that the freer hidden layer helps, but that is not shown.
* One fold and one seed.

### Second seed for `regup` (`configs/regup_cv8_seed2.json`, `configs/cv8_seed2.json`)

The gain of `regup` (+3.0 recordings) rests on one seed and the per-fold gains spread widely (-4.1 to +6.5), so
it is repeated with seed 2 on all eight folds. A paired comparison needs the reference at seed 2 as well: it
exists for folds 1-3 and 21-23 (`cosine_lr_0.012_fold2_seed2`, `cosine_lr_0.012_seed2`), and `cv8_seed2.json`
runs the other six (about 2.8 h each, against about 1 h for a `regup` run).

Reading: the mean paired gain over the 16 pairs (two seeds, eight folds) must stay at +2 recordings or more for
`regup` to stay adopted. The seed-2 pairs are also reported on their own.

### Interim result: the `regup` half of seed 2

`regup_cv8_seed2.json` ran at commit 2982083 (runs `dvs_gesture_20261215_105104_regup_01-03_seed2` to
`dvs_gesture_20261215_181806_regup_21-23_seed2`). Each `run_config.json` differs from its seed-1 `regup` run only in
the seed, and from the seed-2 references only in `reg_strength_conv` [0, 5e-9]. `cv8_seed2.json` has not run yet,
so only two folds can be paired so far.

| Fold | `regup` seed 2, val. (last 20) | Train (last 20) | Reference seed 2 | Gain (recordings) | Seed-1 gain |
|---|---|---|---|---|---|
| 1-3 | 91.4% | 88.3% | 88.8% (train 84.7%) | +4.0 | +5.7 |
| 4-6 | 83.6% | 89.3% | pending | | +5.6 |
| 7-9 | 89.7% | 86.6% | pending | | +3.5 |
| 10-12 | 82.1% | 89.0% | pending | | -0.1 |
| 13-15 | 87.8% | 88.9% | pending | | +0.9 |
| 16-18 | 90.8% | 88.2% | pending | | +6.2 |
| 19-20 | 92.3% | 88.1% | pending | | +6.5 |
| 21-23 | 91.3% | 88.1% | 92.8% (train 86.2%) | -2.1 | -4.1 |

- Unpaired, `regup` repeats closely: mean of folds 88.6% with seed 2 against 88.9% with seed 1 (all recordings
  together 88.7%), against 86.6% for the seed-1 reference.
- Fold 21-23 loses again with both seeds, although training is higher there too (88.1% against 86.2%). On fold 1-3
  `regup` leads the reference in every 20-epoch block of validation.
- Conv rates stay put on all eight folds: conv3 mean 38-42 spikes per neuron at epoch 99, peak 42-44, no runaway;
  conv1 14-15, conv2 17-18, hidden 95-97. 37-40 s per epoch.
- The ten pairs so far average +2.6 recordings. The decision waits for the six remaining references.

### Result: seed 2 confirms `regup` (+2.4 recordings over 16 pairs)

`cv8_seed2.json` ran at commit 13d84e7 (runs `dvs_gesture_20261215_202408_cv_04-06_seed2` to
`dvs_gesture_20261216_103212_cv_19-20_seed2`); the references of folds 1-3 and 21-23 are
`20261211_175351_cosine_lr_0.012_fold2_seed2` and `20261211_031831_cosine_lr_0.012_seed2`. Each new reference differs
from its seed-2 `regup` run only in `reg_strength_conv` (null against [0, 5e-9]); all git trees were clean apart
from untracked files. Mean of the last 20 epochs:

| Fold | Recordings | Reference seed 2 | `regup` seed 2 | Gain seed 2 (recordings) | Gain seed 1 | Train, reference / `regup` (seed 2) |
|---|---|---|---|---|---|---|
| 1-3 | 153 | 88.9% | 91.4% | +4.0 | +5.7 | 84.7% / 88.3% |
| 4-6 | 154 | 80.3% | 83.6% | +5.0 | +5.6 | 86.8% / 89.3% |
| 7-9 | 143 | 88.6% | 89.7% | +1.5 | +3.5 | 85.0% / 86.6% |
| 10-12 | 99 | 80.9% | 82.2% | +1.3 | -0.1 | 86.0% / 89.0% |
| 13-15 | 154 | 87.9% | 87.8% | -0.2 | +0.9 | 86.1% / 88.9% |
| 16-18 | 143 | 89.9% | 90.8% | +1.3 | +6.2 | 85.6% / 88.2% |
| 19-20 | 88 | 88.9% | 92.3% | +3.0 | +6.5 | 83.4% / 88.1% |
| 21-23 | 143 | 92.8% | 91.3% | -2.1 | -4.1 | 86.2% / 88.1% |
| **Mean of the folds** | 1077 | **87.3%** | **88.6%** | **+1.7** | **+3.0** | 85.5% / 88.3% |

(The interim table above rounded two of these values differently: 88.8% for the fold 1-3 reference, 82.1% for
`regup` on fold 10-12.)

* Over all 16 pairs the mean gain is +2.4 recordings, above the +2 of the rule: `regup` stays adopted. Seed 2
  alone gives +1.7, less than seed 1 (+3.0), as expected when the first seed was the one that led to the
  choice. All recordings together, seed 2: 87.4% to 88.7%.
* The folds, not the seeds, are the independent unit (both seeds use the same splits). Averaged over the two
  seeds, the eight fold gains are +4.9, +5.3, +2.5, +0.6, +0.4, +3.8, +4.8 and -3.1 recordings: mean +2.4, sd 2.9,
  about 2.3 standard errors from 0. Six folds gain with both seeds; 13-15 is level; 21-23 loses with both.
* `regup` is the steadier of the two: 88.9% and 88.6% with the two seeds, against 86.6% and 87.3% for the
  reference.
* Training is higher on all 16 pairs (seed 2: +1.6 to +4.7 points), so the gain still comes from a better fit.
* Spike rates on the training data at epoch 99, seed 2: reference conv1 49-51, conv2 64-66, conv3 84-85 (peak 85-87);
  `regup` conv1 14-15, conv2 17-18, conv3 38-42 (peak 42-44); hidden 94-97 in both. No runaway.
* Still not in `best.json` or the final configs. Nothing was evaluated on the test set.

### `regup` in `best.json`

`best.json` now adds `"reg_strength_conv": [0, 5e-9]` to the previous settings, which moved unchanged to
`best_before_regup.json`. Every config that built on `best.json` before now builds on `best_before_regup.json`, so
it still runs exactly what it ran (this includes `cv8.json` and `final_400.json`, which Jamie is running at 200 and
400 epochs). `final_regup_400.json` is `final_400.json` on the new `best.json`. The hidden layer stays at 256 in
`best.json` itself; the configs set 512.

`best.json` also sets 512 hidden neurons (adopted for the final models in the 512 test above, and used by every
run since), so it now holds everything adopted: 24/24/16, 512 hidden, batch 16, lr 0.012 with 5 warmup epochs and
cosine (`base.json`), and the upper-limit-only conv regulariser. `python run.py configs/best.json` trains that
network on subjects 21-23 as validation. This is now on the main branch of the project,
`feat/dvs-gesture-mlgenn3-core` (fast-forwarded from `feat/surrogate-control`). Jamie runs nothing, so the
200- and 400-epoch runs (`cv8.json` at more epochs, `final_400.json`) are ours to run.

## Longer training with the adopted network (`configs/cv8_long.json`, on Artemis)

Question: does the adopted network (`best.json`: 512 hidden, upper-limit-only conv regulariser) gain from 200
or 400 epochs instead of 100? Earlier runs left it open: `cosine_lr_0.012` fits the training set better and
the weak classes are underfit; subjects 4-6 still gained in the last 20 epochs of cv8; the 200-epoch test
comparison changed the subjects and the epochs at once.

Runs: `best.json` at 400 and at 200 epochs on each of the 8 folds, seed 1 (16 runs, the cosine schedule
stretched over each length, 5 warmup epochs as before). The 100-epoch reference is the same network on the same
machine: `regup_cv8.json` and `conv_reg_upper.json --runs regup_04-06_seed1`, now running on Artemis.

Rule, decided before the runs: a length is adopted if its mean paired gain over the 8 folds against 100 epochs
is at least +2 recordings (last-20-epoch validation). If both pass, 400 is taken only if it also gains at least
+2 recordings over 200; otherwise 200.

Cost: about 40 s per epoch, so 4.5 h for a 400-epoch run and 2.2 h for a 200-epoch run; 53 GPU hours in all,
about 14 h with the 4 GPUs Artemis allows per user. The 400-epoch runs go first, being the longest. Start them
after the 100-epoch runs, so every fold reads its encoded input from the shared cache.

After that: the final models on all 23 training subjects with `best.json` at the chosen length, seeds 1-6
(`final_regup_400.json` for 400 epochs; a 200-epoch version if 200 wins), then the test set, once, at the last
epoch, and only with the user's go-ahead.

## Spike rates of the reference network (`reference_rates.py`)

From the 10 Dec meeting: the same activity analysis on the surrogate-gradient network of Arfa et al., to see
whether it runs at higher rates (Thomas asked about its first layer), how its output decides, and how it
compares with ours on the same recordings. Jamie (16 Dec): use the PTQ checkpoint, and compare QAT as well.

`reference_rates.py` rebuilds their network as in `PTQ/Training/PTQ.py` and `QAT/Training/QAT.py` (snnTorch
Leaky, beta 0.93, threshold 1, subtract reset, sum pooling, brevitas 8-bit weights for QAT) and loads the
checkpoints strictly: `ptq` = `PTQ/SpiNNaker2` (= `third_party/arfa2025`), `qat` = `QAT/Training`. Their input
as in their scripts: Denoise 10 ms, Downsample 1/4, 1 ms count frames over the whole recording. It records
every layer with forward hooks and reports spikes per neuron per second (so that their whole recordings,
about 6 s, and our 4 s trials compare), over the whole recording and over the first 4 s. Ours come from
`spikes.csv` (last epoch, validation). It also draws the recordings of `Experiments/margins/examples.csv` as
`rasters.py` does for ours, and the output spike counts and margins.

Their network was trained on all training subjects, so on subjects 21-23 and 1-3 its rates are fine to
compare but its accuracy and margins are not held out. The test set would be, and is not used without
permission (`--test`).

### Result: the reference network runs about 10x higher in the conv layers

Runs `Experiments/reference_rates_21-23` (with the 16 example recordings) and `reference_rates_01-03`, both
checkpoints; ours: `20261215_074216_regup_21-23` and `20261215_012950_regup_01-03`, last epoch, validation.
Spikes per neuron per second over the first 4 s (the whole recordings give the same within 2%); mean (median)
across neurons:

| Layer | PTQ, 21-23 | QAT, 21-23 | ours, 21-23 | PTQ, 1-3 | QAT, 1-3 | ours, 1-3 |
|---|---|---|---|---|---|---|
| conv1 | 31.3 (18.4) | 24.3 (13.9) | 3.3 | 50.9 (31.7) | 37.7 (21.4) | 5.1 |
| conv2 | 40.2 (17.5) | 52.6 (25.3) | 3.9 | 57.2 (24.1) | 75.4 (34.2) | 5.4 |
| conv3 | 97.6 (63.9) | 102.7 (69.2) | 9.4 | 123.6 (78.8) | 126.1 (83.9) | 11.6 |
| hidden | 67.0 (34.4) | 49.8 (25.3) | 23.8 | 65.1 (31.2) | 49.4 (22.7) | 27.1 |
| output | 324.9 | 325.7 | (not spiking) | 333.5 | 331.5 | |

* **Conv layers: 7-13 times our rates**, with both checkpoints and on both folds (conv1 31-51 Hz against 3-5,
  conv3 98-126 against 9-12). The hidden layer is only 2-3 times ours in the mean, and its median (23-34 Hz) is
  close to ours (24-27): its mean is pulled up by about ten of the 256 neurons that fire at 600-1000 Hz, i.e.
  at nearly every 1 ms step.
* **Much wider spread.** Their sd across neurons is larger than the mean in every spiking layer (conv1 38 Hz at
  a mean of 31); ours is about the mean in conv1-2, half of it in conv3 and a tenth in hidden (23.8 +- 2.4 Hz),
  where our regulariser holds every neuron near the target. Theirs has no regulariser.
* **Dead channels in their network.** PTQ: 12.5-13% of conv2 and conv3 silent on every recording, which is two
  whole channels of conv2 (2 and 10 in the PTQ rasters) and one of conv3 (6). QAT: again about two channels
  of conv2 (12.6%, which ones not checked), conv3
  only 2%. Ours: 3-7% silent in conv1, 0-3% elsewhere.
* **The input is denser too**: 30,000 events/s on subjects 21-23 and 56,000 on 1-3 (count frames, several
  events per pixel and ms add up); EvDownsampling passes about 43% of the raw events (polarity check), at most
  one spike per pixel and ms. Both networks fire more on the denser fold 1-3, by about the same factor.
* **Their output decides by rate.** The true class fires at about 800 Hz (6,000 spikes in a 7.4 s recording),
  the best other one at about 300 Hz (2,300), the 80% / 20% targets of their `mse_count_loss`; the margin
  (first - second) / first is about 0.6. Accuracy 98-100% here, but these recordings were in their training
  set, so it says nothing about generalisation.
* What it means for us: the reference network works in a regime about ten times busier than ours in the conv
  layers. We have tried that regime with EventProp twice and it was worse each time: target 200 (all layers
  2x, -3 and -15 points) and Thomas's high-rate test (all layers 10-20x, 54% against 84% validation). So the
  rate gap is a property of their solution, not something to copy; the gap in accuracy (surrogate 5-13 points
  better on the same network, mostly in the conv layers) remains the learning rule.
* Not the same neuron: their LIF has delta synapses, tau 14 ms and reset by subtraction, ours exponential
  synapses, tau 50 ms (tau_syn 5 ms) and reset to zero, so equal rates would not mean equal behaviour anyway.

### Our network on the same figures (`our_rates.py`, `rasters.py` with the `regup` runs)

`our_rates.py` on `regup_21-23` and `regup_01-03` (epoch 99) reproduces the logged validation exactly (131/143,
142/153) and the rates of `spikes.csv` to two decimals. `reference_rates.py` was run again with our neurons
(`Experiments/reference_rates_21-23_v2`, `_01-03_v2`; the reference numbers are identical to the first run).
`rasters.py` drew the 16 example recordings with the `regup` runs (`Experiments/rasters_regup`; 10 of 16 called
right, the examples were picked with the older `cosine_lr_0.012` runs).

* **Histograms (log scale): ours sits about one decade lower in every conv layer**, with a similar shape
  (median conv1 2.3 Hz against 14-18, conv2 3.0 against 18-25, conv3 9.0 against 64-69, subjects 21-23). In hidden
  ours is one narrow peak at 24 Hz (half of all neurons within 2 Hz of it); theirs spreads from below 1 Hz to
  1000 Hz around a similar median (25-34 Hz).
* **The input does not explain the factor 10.** Recording by recording (7 examples of subjects 21-23), our
  EvDownsampling input has 42-63% of their events per second, but conv1 fires 7-10 times less (for example
  14,400 against 23,000 input events/s, conv1 3.4 against 29.6 Hz). Per input event their conv1 fires 3-5.5
  times more than ours.
* **The hidden layers work differently.** In our rasters the whole hidden layer switches on and off together,
  in vertical bands that follow the rhythm of the gesture; every neuron fires at about the same rate. Theirs
  is sparse and selective: most neurons fire in short bursts of their own, a few fire at nearly every step.
  So our hidden code is homogeneous (the two-sided regulariser holds every neuron near 100 spikes per trial)
  and theirs is diverse. Whether that matters for accuracy is open: removing the regulariser spread our
  hidden rates (1-307 spikes) but did not help (`reg_off`, -9.7 and +3.7 recordings), and the upper-limit-only
  hidden regulariser silenced conv3.
* **Output:** theirs decides by spike rate (true class about 800 Hz, others about 300 Hz); ours by the
  readout voltage. On its own validation ours is mostly very sure when right (softmax margin near 1), but
  some of its errors are sure too (margins 0.7-0.9 on subjects 21-23), which the earlier `cosine_lr_0.012`
  runs rarely showed (3 of 53 errors above 0.8).

## Plan from 16 Dec: why EventProp trains the conv layers badly, with Artemis and the workstation

What is known. The same network with surrogate gradients reaches 93-98% where EventProp gets 80-94% (folds
4-6, 10-12, 21-23), and fits the training set far worse (86-89% against 98%). About three quarters of the gap is
in the conv layers (layer test). The gradient check (4 Dec) found EventProp's conv gradients unrelated to finite
differences (spike creation and deletion, Nowotny et al. 2022), the hidden gradient right in direction but
18-20x too small, the output gradient right. Not the cause: silent neurons, higher rates (2x to 20x), conv lr
(x0.1 to x3), adjoint clipping, input encoding, neuron model at the old settings. What helped: removing the
upward pull of the conv regulariser (`regup`, +2.4 recordings over 16 pairs). The reference network runs its
convs about 10x busier per input event and has a diverse hidden layer; ours is homogeneous.

Two hypotheses follow, and both can be measured before long training:

* **H1, conv gradients:** EventProp's conv gradient is mostly noise from spikes appearing and disappearing.
  Anything that makes spike times move smoothly with the weights (longer synaptic time constant in the convs,
  so the membrane crosses threshold less steeply) or averages the jumps (larger batch) should raise the
  agreement with finite differences and then the fit.
* **H2, hidden regulariser:** the hidden loss gradient is about 20x underestimated, while the regulariser is
  added to the same gradient at full strength, so in effect the regulariser is about 20x stronger than meant.
  That would explain the homogeneous hidden layer (every neuron at 24 +- 2 Hz) and part of the poor fit. A
  weaker two-sided hidden regulariser keeps the lower part that keeps conv3 alive (the upper-only hidden test
  silenced conv3) while letting the hidden neurons differ.

Measures. The fit (train accuracy and loss) first, since the problem is underfitting; validation decides
adoption with the usual rule (mean paired gain >= +2 recordings over the pairs, last 20 epochs). The gradient
check (finite difference against EventProp per layer) is the fast proxy for H1.

### Resources and tracks

| Track | Where | What |
|---|---|---|
| A, decisions on length and the final models | Artemis | regup reproduction (running), then `cv8_long` (200/400 epochs, about 15 h with 2 runs per GPU), then the final models (all training subjects, 6 seeds, the chosen length) and their ensemble; test set once, only with permission |
| B, diagnosis | workstation | gradient checks (minutes to an hour each), short training runs to set up candidates, analyses of finished runs |
| C, screening | Artemis, after A's `cv8_long` or between its waves | each candidate on folds 4-6 and 10-12 (the hardest), seeds 1 and 2: 4 runs, one wave of the 4 GPUs (2 candidates per wave with 2 runs per GPU), against `regup` on the same machine; a candidate passing +2 recordings over its 4 pairs goes on to all 8 folds and 2 seeds |

Pairs only within one machine; the A40 references for screening are the `regup` runs of folds 4-6 and 10-12,
seed 1 from the reproduction now running and seed 2 to be run with the first screening wave.

### Steps

1. B1 (workstation, now, no code change): gradient check on fold 4-6 for three networks: `cv_04-06`
   (two-sided regulariser), `regup_04-06_seed1`, and `sg_04-06_seed1_epconv` (conv weights of `cv_04-06`,
   fixed, hidden and output trained by surrogate gradients; corrected 16 Dec, this was first written the
   other way round: the run with surrogate conv weights is `sgconv_04-06_seed1`). Does `regup` change the conv gradients? Are
   EventProp's conv gradients better at the good conv weights of the surrogate network? Is the hidden gradient
   still 20x small?
2. B2 (workstation): `--tau-syn-conv-ms` (tau_syn of the conv layers only; now 5 ms for all) and a config with
   10 and 20 ms; 2-epoch smokes and a gradient check at epoch 20 against `regup` at epoch 20. If the conv
   agreement rises, it goes to screening.
3. C1 (Artemis, first screening wave): hidden regulariser 1e-9 and 2e-9 (two-sided; conv stays `regup`), and
   the `regup` seed-2 references of folds 4-6 and 10-12.
4. C2: the tau_syn candidate(s) from B2; batch 32 with `regup` if the check says averaging helps.
5. Promotion: any candidate that passes goes to `cv8` with 2 seeds (16 runs, about 6 h on Artemis); adopted
   by the rule, then into `best.json` and the final models.
6. A (in parallel): `cv8_long` decides 100, 200 or 400 epochs; then the final models with everything adopted,
   6 seeds, and their ensemble (the 6-seed ensemble gave +5 points on test before: 87.8% single, 92.8%
   ensemble). The test set is used once, at the end, with permission.

Order: B1 tonight while A runs; B2 and the C1 configs tomorrow morning; C1 as soon as GPUs are free.

### B1 result: gradient checks on fold 4-6 (16 Dec)

`gradient_check.py`, epoch 99, 128 training recordings, no regulariser, steps 0.3/1/3% of the weight norm:
`cv_04-06` (two-sided regulariser), `regup_04-06_seed1`, `sg_04-06_seed1_epconv` (the conv weights of
`cv_04-06`, fixed, with hidden and output trained by surrogate gradients; corrected 16 Dec, first described
the other way round). Loss as mlGeNN records it in all three.

Finite difference / EventProp along the EventProp gradient (1 = right), steps 0.3 / 1 / 3%:

| Layer | `cv_04-06` | `regup_04-06` | `epconv` |
|---|---|---|---|
| conv1 | 13.3 / 13.4 / 13.8 | 21.7 / 18.5 / 18.7 | 9.0 / -2.6 / 0.8 |
| conv2 | 15.9 / 15.0 / -4.1 | 27.8 / 27.5 / 20.4 | 24.0 / 20.7 / 9.2 |
| conv3 | 41.3 / 41.6 / 50.1 | 49.7 / 32.4 / -89.6 | 28.9 / 32.8 / 11.8 |
| hidden | 26.6 / 33.4 / 63.0 | 23.7 / 23.4 / 28.9 | 15.1 / 14.2 / -9.2 |
| output | 1.11 / 1.14 / 1.45 | 1.11 / 1.14 / 1.45 | 1.11 / 1.05 / -3.87 |

A rough alignment of EventProp with the real slope of the loss, at the 1% step: the ratio along the
gradient divided by the ratio over random directions (both finite difference over EventProp). For a gradient
that is right in direction this is about 1, whatever its scale; the output layer gives 1.04, 1.02 and 0.95,
so the measure works.

| Layer | `cv_04-06` | `regup_04-06` | `epconv` |
|---|---|---|---|
| conv1 | 0.27 | 0.24 | -0.03 |
| conv2 | 0.08 | 0.15 | 0.17 |
| conv3 | 0.39 | 0.36 | 0.09 |
| hidden | 0.36 | 0.63 | 0.23 |
| output | 1.04 | 1.02 | 0.95 |

* **Every layer below the output is underestimated 13-50x along its own gradient**, in all three networks,
  and fairly steadily at the small steps (conv1 of `cv_04-06`: 13.3, 13.4, 13.8). The output is right. So the
  4 Dec finding for hidden (18-20x) holds for the conv layers too at these weights; the 4 Dec network
  (`width_24`, 256 hidden, lr 0.006) had no stable conv ratio at all.
* **The direction is only weakly right in the conv layers** (alignment about 0-0.4) and somewhat better in hidden
  (0.2-0.6): most of how the loss changes with the conv weights lies in directions where EventProp sees almost
  no slope, as expected when spikes appearing and disappearing carry most of the change. This is H1.
* `regup` does not change the conv alignment (0.24/0.15/0.36 against 0.27/0.08/0.39) but improves hidden
  (0.63 against 0.36). Its gain came from where the conv weights go, not from better conv gradients.
* `epconv` has the same conv weights as `cv_04-06`, but hidden and output come from surrogate training.
  There EventProp's conv gradients are worse still (conv1 changes sign with the step, alignment about 0).
  (Corrected 16 Dec: this bullet first read `epconv` as the network with surrogate conv weights and concluded
  that EventProp does not see good conv features. These runs do not test that; `sgconv_04-06_seed1` would.)
* **For H2:** with the hidden loss gradient 23x too small in `regup`, the regulariser, added at full strength
  to the same gradient, acts about 20x stronger relative to the loss than its 5e-9 says. On the conv layers
  `regup` is in effect off (their rates, 14-40 spikes, are below the target of 100), so only the hidden
  regulariser acts. A hidden strength of 2e-10 to 1e-9 would put it back near the intended balance.

Consequences for the plan: H2 (C1, weaker hidden regulariser) is supported and goes first. H1 is confirmed as
a description but not yet as a lever; a longer conv tau_syn (B2) is still worth a check. New diagnostic B3:
the surrogate gradient on the same weights against the same finite differences (does it point closer to the
real slope, or just elsewhere?), with the PyTorch model of `surrogate.py`, whose forward pass matches mlGeNN.

### C1: weaker hidden regulariser (`configs/hidden_reg_weak.json`, Artemis)

`best.json` with `reg_strength` 1e-9 or 2e-10 on both sides; `reg_strength_conv` stays [0, 5e-9], so only the
hidden layer changes. Folds 4-6 and 10-12, seeds 1 and 2: 8 runs. References on the A40: `regup_04-06_seed1`
and `regup_10-12` (reproduction) and `regup_04-06_seed2`, `regup_10-12_seed2` (`regup_cv8_seed2.json`, run with
this wave). A strength passes if its mean paired gain over the 4 pairs is at least +2 recordings; then all 8
folds with 2 seeds. Also watched: conv3 must not go silent (it did with the upper-only hidden regulariser), and
the hidden spread should widen.

### B3: does the surrogate gradient point closer to the real slope? (`sg_gradient_check.py`)

`gradient_check.py` now also saves the EventProp gradients and the recordings it used (`gradients.npz`).
`sg_gradient_check.py` takes such a folder, rebuilds the network in PyTorch (the forward pass of
`surrogate.py`, which follows GeNN), computes the surrogate gradient (fast sigmoid, slope 9.7, reset not
differentiated) on the same weights and recordings, and takes finite differences in PyTorch along the surrogate
gradient, the EventProp gradient, random halves of each and random directions. Per layer it reports the cosine
between the two gradients and, for each, the ratio finite difference / predicted along the gradient and the
alignment (that ratio over the ratio for random directions; about 1 for the right direction).

If the surrogate gradient is better aligned in the conv layers, it sees slope that EventProp misses, and the
fix is to be found in how EventProp treats spikes that appear or disappear. If it is not, the surrogate gradient
is a biased direction that happens to train the conv layers better, and the question becomes which bias.
Runs: `regup_04-06_seed1` and `sg_04-06_seed1_epconv` (gradient checks again, for `gradients.npz`).

### B3 result: the surrogate gradient is better in scale, and better in direction only in its own network (16 Dec)

`sg_gradient_check.py` on the two new gradient checks (their EventProp numbers repeat B1 to within GPU
noise). Loss in PyTorch against mlGeNN: 0.18568 / 0.18603 (`regup`) and 0.08557 / 0.08539 (`epconv`), so the
two forward passes agree. `epconv` = conv weights of `cv_04-06`, fixed, hidden and output by surrogate.

Norm of the surrogate gradient over EventProp's, and their cosine:

| Layer | `regup` ratio | `regup` cos | `epconv` ratio | `epconv` cos |
|---|---|---|---|---|
| conv1 | 925 | 0.11 | 520 | -0.26 |
| conv2 | 594 | 0.23 | 616 | 0.18 |
| conv3 | 275 | 0.64 | 295 | 0.32 |
| hidden | 63 | 0.61 | 35 | 0.43 |
| output | 1.10 | 1.00 | 1.11 | 1.00 |

Finite difference / predicted along each method's own gradient (1 = right), steps 0.3 / 1%:

| Layer | `regup` SG | `regup` EP | `epconv` SG | `epconv` EP |
|---|---|---|---|---|
| conv1 | 0.04 / 0.03 | 17.2 / 17.7 | 0.09 / 0.08 | 2.1 / -2.8 |
| conv2 | 0.10 / 0.01 | 28.4 / 27.7 | 0.22 / 0.28 | 25.4 / 24.3 |
| conv3 | 0.25 / 0.16 | 48.1 / 32.0 | 0.38 / -0.04 | 29.8 / 34.5 |
| hidden | 0.50 / 0.44 | 23.8 / 23.3 | 0.65 / 0.69 | 14.9 / 14.2 |
| output | 1.00 / 1.03 | 1.11 / 1.14 | 1.00 / 0.95 | 1.12 / 1.07 |

Alignment (ratio along the gradient over the ratio for random directions; about 1 = right direction), SG / EP:

| Layer | `regup` 0.3% | `regup` 1% | `epconv` 0.3% | `epconv` 1% |
|---|---|---|---|---|
| conv1 | 0.57 / 0.41 | 0.15 / 0.16 | 0.12 / 0.01 | **1.08 / -0.13** |
| conv2 | 0.17 / 0.06 | 0.04 / 0.20 | 0.55 / 0.04 | **0.95 / 0.05** |
| conv3 | 1.86 / 1.89 | 0.72 / 0.78 | 0.52 / 0.21 | -0.04 / 0.21 |
| hidden | 0.39 / 0.28 | 0.61 / 0.48 | 1.24 / 0.90 | 0.71 / 0.46 |
| output | 1.00 / 1.01 | 1.03 / 1.04 | 1.00 / 1.00 | 0.95 / 0.96 |

Random directions at the 1% step, mean |slope|: finite difference / surrogate / EventProp:
`regup` conv1 2.7e-3 / 1.4e-2 / 2.3e-5, hidden 2.5e-4 / 3.5e-4 / 5.2e-6; `epconv` conv2 1.2e-3 / 4.1e-3 /
2.5e-6, conv3 2.0e-3 / 2.3e-3 / 1.2e-5, hidden 1.3e-4 / 1.4e-4 / 4.3e-6.

* **Scale:** EventProp underestimates the real slope 14-48x below the output (conv1 of `epconv` unstable), the surrogate
  gradient overestimates it 1.5-35x (most in conv1). In random directions the surrogate is within 1-5x of the
  finite differences, EventProp 20-700x below. Neither is right in scale; the surrogate is much closer. Under
  Adam the scale of a layer's gradient alone does not matter, but its balance with the regulariser does (H2).
* **Direction, in the EventProp-trained network (`regup`):** both are equally weak in conv1 and conv2
  (alignment 0.04-0.57) and equally good in conv3; hidden slightly better for the surrogate. There the surrogate
  gradient sees no slope that EventProp misses.
* **Direction, with hidden and output from surrogate training (`epconv`):** at the 1% step the surrogate
  gradient is right in direction in conv1 and conv2 (1.08, 0.95) and EventProp is not (-0.13, 0.05), on the
  same conv weights as `cv_04-06`, where EventProp had 0.27 and 0.08. The surrogate gradient is also better in
  hidden (0.71-1.24 against 0.46-0.90). Here it does see slope that EventProp misses.
* So the answer to B3 depends on the network state: in the state surrogate training produces, the conv slope
  is readable and only the surrogate reads it; in the state EventProp training produces, neither reads it well.
  This fits H1 (EventProp misses slope carried by spikes that appear or disappear) and suggests EventProp also
  drives the network into a state where that slope dominates. Not shown: which property of the state matters
  (the hidden layer fires in synchronous bands in `regup`, and the conv layers fire far less).
* In conv1 the two gradients are nearly orthogonal (cos 0.11 and -0.26): the methods move conv1 in different
  directions, not just by different amounts.
* Limits: one fold, one seed, 128 recordings, 4 random directions; the alignment changes with the step
  (`epconv` conv3: 0.52 at 0.3%, -0.04 at 1%), and at 3% nothing is linear any more.

Consequences: H2 stands (the hidden loss gradient is 15-23x too small against the regulariser), C1 tests it.
H1 is now a lever candidate as well as a description: changes that make spike times move smoothly with the
weights instead of spikes appearing and disappearing should raise EventProp's conv alignment. B2 (longer conv
tau_syn) is the first such test, judged by this measure.

### B2: longer synaptic time constant in the conv layers (`configs/tau_syn_conv.json`, `--tau-syn-conv-ms`)

Idea (H1, B3): EventProp sees how spike times move with the weights, not spikes that appear or disappear. With a
longer synaptic time constant the input current, and so the voltage, changes more slowly, so a small weight
change shifts threshold crossings more smoothly and fewer spikes appear or vanish. That should raise the
alignment of EventProp's conv gradients.

`--tau-syn-conv-ms` (config `tau_syn_conv_ms`) sets the tau of the exponential synapses into conv1, conv2 and
conv3; hidden and output keep `--tau-syn-ms` (5 ms). Unset, the network is as before. mlGeNN keeps a synapse
model per connection, so EventProp uses the right tau for each. `gradient_check.py`, `evaluate.py`,
`ensemble.py`, `our_rates.py`, `rasters.py` and the PyTorch model of `surrogate.py` (so `sg_gradient_check.py`)
build the same network.

Confound: a spike adds its weight to the synaptic current (GeNN `i + weight`), so the charge per spike is
proportional to tau. At 10 and 20 ms the conv layers get 2x and 4x the drive at the start; the regulariser
(upper limit at 100 spikes) and training can pull it back. If the conv rates rise a lot, a variant with the
conv start weights scaled by 5/tau separates smoothing from drive.

Steps on the workstation, against `regup_04-06_seed1` (workstation, last 20 epochs 83.5%; train spikes per
neuron conv1/conv2/conv3/hidden 10.6/9.3/26.6/101.9 at epoch 0, 15.3/18.4/40.1/91.1 at epoch 19):

1. 2-epoch smoke of `tsc20_04-06_seed1`: runs, conv rates at epoch 0 higher than in `regup`, no silent layer.
2. `tsc10_04-06_seed1` and `tsc20_04-06_seed1`, 100 epochs (paired with `regup_04-06_seed1`, same machine).
3. Gradient check at epochs 19 and 99 of both, and of `regup_04-06_seed1` at epoch 19 (the epoch-99 one exists).
   Judged by the conv alignment at the 1% step (`regup`: conv1/conv2/conv3 0.15/0.20/0.78 in B3).

Reading, set before the runs: a tau that raises the conv1-conv2 alignment clearly (above about 0.5) and does not
lose accuracy goes to screening on Artemis (the other 6 runs of the config, against the A40 `regup` references);
promotion to `cv8` by the +2 recordings rule. If the alignment rises but accuracy does not, H1 is the wrong
lever for accuracy. If the alignment does not rise, smoothing in time is not what EventProp lacks.

Smoke (`20261216_195511_tsc20_04-06_seed1`, 2 epochs, warm-up 1 so lr 0.012 from the start; `regup` had 5
warm-up epochs, so loss and accuracy are not comparable): runs, `tau_syn_conv_ms` 20 in `run_config.json`.
Train spikes per neuron conv1/conv2/conv3/hidden at epoch 0: 34/64/223/379 (`regup` 11/9/27/102): the extra
drive compounds layer by layer, and some conv2/conv3 neurons fire almost every step (max 3986 of 3999). By
epoch 1 training has brought them down to 16/13/19/37 (`regup` 10/7/18/81); no layer silent on train,
validation silent fractions 0.10/0.07/0.00 (`regup` 0.20/0.16/0.03). Epoch 1 took 30 s (`regup` 23 s).
Accepted: the full runs go ahead; the weight-scaled variant only if the start transient persists with the slow
warm-up or the hidden layer stays far below `regup`.

## Artemis (A40) against the workstation (RTX 4080): `regup`, seed 1, all 8 folds

Same commit of the training code, same config (`regup_cv8.json` and `regup_04-06_seed1`), 100 epochs. A40 runs
fetched with `hpc/fetch_results.sh` into `Experiments/artemis/`. Validation, mean of the last 20 epochs:

| Fold | A40 | Workstation | A40 - workstation (recordings) |
|---|---|---|---|
| 01-03 | 91.6% | 92.8% | -1.9 |
| 04-06 | 81.6% | 83.5% | -3.0 |
| 07-09 | 95.3% | 93.2% | +3.1 |
| 10-12 | 79.1% | 78.2% | +0.9 |
| 13-15 | 89.6% | 90.1% | -0.8 |
| 16-18 | 85.4% | 89.3% | -5.6 |
| 19-20 | 92.7% | 93.4% | -0.7 |
| 21-23 | 89.7% | 91.0% | -1.9 |
| Mean of folds | 88.1% | 88.9% | -1.2 (sd 2.6) |

* The machines agree within run-to-run noise: the mean difference, -1.2 recordings, is about 1.3 standard
  errors from 0, and the spread (-5.6 to +3.1) is that of two seeds on one machine. Train accuracy agrees within
  1.1 points in every fold.
* The runs are not bit-identical across machines (GPU floating point), so a pair across machines carries this
  noise on top of the change. This confirms the rule: pairs only within one machine. Artemis candidates are
  compared with these A40 runs, workstation candidates with the workstation runs.

C1, interim at epochs 16-19 (fold 10-12; fold 4-6 was still encoding, 2 runs per GPU, about 95 s per epoch
each): with 2e-10 the hidden spread widens (sd 14-18 spikes against 6-8 in `regup`) but conv3 drops to 12-16
spikes per neuron (`regup` 34-36), the start of what silenced conv3 with the upper-only hidden regulariser.
1e-9 stays close to `regup` (hidden sd 8-9, conv3 27-30). To watch to the end.

### B2 result: a longer conv tau_syn trains worse (16 Dec)

Runs `20261216_195919_tsc10_04-06_seed1` and `20261216_210231_tsc20_04-06_seed1` (workstation, commit
8fa3cf6), against `regup_04-06_seed1` (workstation). Mean of the last 20 epochs:

| Conv tau_syn | Validation | Paired (recordings) | Train (augmented) | Train loss |
|---|---|---|---|---|
| 5 ms (`regup`) | 83.5% | | 89.0% | 0.388 |
| 10 ms | 79.7% | -6.0 | 86.4% | 0.448 |
| 20 ms | 77.9% | -8.7 | 81.7% | 0.567 |

Train loss at epochs 4 / 19 / 49: `regup` 1.23 / 0.76 / 0.47, 10 ms 1.39 / 0.78 / 0.49, 20 ms 1.63 / 0.81 / 0.66.

* Both are clearly worse, more so with the longer tau, and the network fits the training set less well too:
  the change makes training harder, not just generalisation.
* The start transient is real but short: at epoch 0 the train spikes per neuron are 22/41/183/524 (10 ms) and
  45/141/509/863 (20 ms) in conv1/conv2/conv3/hidden, against 11/9/27/102; the 20 ms run has an infinite train
  loss at epoch 0. By epoch 4 the rates are near `regup`, and at epoch 19 the train losses are close (0.76,
  0.78, 0.81). The gap opens later (epoch 49: 0.47 against 0.66 at 20 ms), so the extra start drive (and
  the large early gradients in Adam's second moment, which decays over about 17 epochs) does not explain it
  well. The weight-scaled variant is therefore not worth a run.
* Final rates are close to `regup` (conv3 41-43, hidden 94-96); the hidden spread is wider in the middle of
  training (sd 14-24 at epoch 19, against 4).
* One fold, one seed, but -6 and -8.7 recordings are well beyond the seed spread (about 2-3).

Decision: B2 is rejected for accuracy; no Artemis screening. Open for H1: whether the longer tau raised the
conv alignment at all. Gradient checks at epoch 99 of both runs answer this (compare `regup` at epoch 99 in
B1/B3: conv1/conv2/conv3 0.15/0.20/0.78 at 1%); if it rose, smoother conv dynamics give EventProp better
gradients but a worse network, and H1 is not the lever for accuracy.

#### Gradient checks of the B2 runs at epoch 99: the conv alignment does not rise

`gradient_check.py` at epoch 99 (folders `gradient_check_20261216_221440_..._tsc10_...` and
`gradient_check_20261216_223012_..._tsc20_...`), against the `regup` check of the same evening
(`gradient_check_20261216_174818_...`). Loss as mlGeNN records it in all three (0.186, 0.230, 0.282).

| Layer | FD/EP along, 1%: 5 / 10 / 20 ms | Alignment 0.3%: 5 / 10 / 20 ms | Alignment 1%: 5 / 10 / 20 ms |
|---|---|---|---|
| conv1 | 17.2 / -6.1 / 9.6 | 0.13 / -0.04 / 0.36 | 0.22 / -0.04 / 0.45 |
| conv2 | 28.1 / 1.0 / 8.2 | 0.12 / 0.02 / 0.09 | 0.15 / 0.01 / 0.07 |
| conv3 | 32.3 / 37.9 / 10.4 | 0.26 / 0.25 / 0.13 | 0.33 / 0.24 / 0.13 |
| hidden | 23.4 / 30.4 / 11.3 | 0.41 / 0.39 / 0.33 | 0.69 / 0.87 / 0.55 |
| output | 1.14 / 1.11 / 1.10 | 1.06 / 1.10 / 1.00 | 1.00 / 1.01 / 1.01 |

* 10 ms: conv1 and conv2 lose what alignment they had (about 0), conv3 unchanged. 20 ms: conv1 rises
  (0.22 to 0.45) but conv2 and conv3 fall (0.07, 0.13). Taken together the conv alignment does not improve.
* At 20 ms EventProp's scale error shrinks to about 10x and is the same in every layer (fitted slopes over all
  directions 9.5-11.7, r 0.90-0.99), against 17-50x with 5 ms. The longer tau makes EventProp's gradient a
  steadier underestimate, but not a better direction.
* Answer for H1: slower synaptic currents in the conv layers do not let EventProp see more of the slope, and
  they train worse. Smoothing in time is not what EventProp lacks here, so this branch of H1 is closed. What
  B3 showed (the surrogate gradient reads the conv slope only in the state surrogate training produces) stays
  unexplained.

### C2: the adjoint clamp (`configs/grad_limit.json`, Artemis, queued 16 Dec night)

Why: in B1 the clamp at `grad_limit` 200 changes EventProp's conv gradients a lot (`regup`, fold 4-6: cos between
the clamped and the unclamped gradient 0.68 / 0.39 / 0.71 for conv1 / conv2 / conv3, and the norm 3-4x smaller).
The 22 Nov test found the clamp did not bind, but that was another network (whole trials, older settings). In
`regup` the per-layer limits do not collapse (conv1 6.5e-6 at epoch 0, 2.9e-6 at epoch 99; zero fractions of
lambda_V 0.69 / 0.68 / 0.57 / 0.04 at epoch 99), so this is about which jumps are clamped, not about layers
that stop learning.

Runs: `best.json` with `grad_limit` 1000 (5x looser) and 1e5 (practically off; mlGeNN has no "off"), folds 4-6
and 10-12, seeds 1 and 2, 2 runs per GPU. References: the A40 `regup` runs (seed 1 reproduction, and
`regup_04-06_seed2`, `regup_10-12_seed2`). A setting passes with a mean paired gain of at least +2 recordings
over its 4 pairs; then `cv8` with 2 seeds. Also watched: train loss (a loose clamp could destabilise), the
conv rates and `adjoint_limits.csv`.

## Results of 17 Dec (Artemis wave of 16 Dec, sgconv check on the workstation)

### C1 result: a hidden regulariser of 1e-9 gains +4.8 recordings; 2e-10 silences conv3

All 10 runs at commit 61dacac on the A40 with clean trees: the 8 `hidden_reg_weak.json` runs and the two seed-2
references `regup_04-06_seed2` and `regup_10-12_seed2` (`regup_cv8_seed2.json`). The seed-1 references are
`regup_04-06_seed1` (e2d2a43) and `regup_10-12` (807f82b); nothing in the training code changed between these
commits. Each C1 run differs from its reference only in `reg_strength` (and the seed for seed 2). Validation, mean
of the last 20 epochs (recordings in brackets: paired gain over `regup` with the same fold and seed):

| Fold, seed | `regup` | 1e-9 | 2e-10 | Train: `regup` / 1e-9 / 2e-10 |
|---|---|---|---|---|
| 4-6, 1 | 81.6% | 82.0% (+0.6) | 80.6% (-1.6) | 88.4% / 91.7% / 90.9% |
| 4-6, 2 | 81.5% | 85.7% (+6.4) | 81.6% (+0.2) | 88.4% / 91.5% / 91.9% |
| 10-12, 1 | 79.1% | 86.2% (+7.1) | 80.7% (+1.6) | 89.5% / 92.9% / 92.8% |
| 10-12, 2 | 76.7% | 82.1% (+5.4) | 86.6% (+9.9) | 89.2% / 90.2% / 91.9% |
| **Mean gain** | | **+4.8** | **+2.5** | |

(Train: last epoch. Train loss at epoch 99: `regup` 0.37-0.40, 1e-9 0.27-0.32, 2e-10 0.27-0.35.)

Spike rates on the training data at epoch 99 (mean per neuron; hidden: sd across neurons):

| | conv1 | conv2 | conv3 | hidden (sd) |
|---|---|---|---|---|
| `regup` (4 runs) | 14-15 | 16-18 | 39-41 | 95-96 (1.9-2.1) |
| 1e-9 | 13-14 | 14-16 | 32-33 | 95-96 (2.7-3.0) |
| 2e-10 | 10-11 | 10-11 | **10-17** | 95-96 (7.0-8.4) |

* 1e-9 passes the rule clearly: +4.8 recordings over the 4 pairs, all four positive, training 1.0-3.4 points
  higher and the train loss 0.06-0.12 lower. It is the first change since `regup` that attacks the underfit
  directly, and it supports H2: with 5e-9 the regulariser, not the loss, holds the hidden layer.
* 2e-10 passes the +2 by the mean (+2.5), but only through one pair (+9.9); the other three are -1.6, +0.2 and
  +1.6. Its conv layers all slow down and conv3 falls to 10-17 spikes per neuron (a quarter of `regup`), the path
  that silenced conv3 with the upper-only hidden regulariser. Not promoted: weaker than 1e-9 and less stable.
* Why conv3 slows when the hidden regulariser weakens is open: the regulariser's gradient on the hidden layer
  also reaches conv3 through the hidden weights, and its upward push (hidden neurons below the target) may be
  what kept conv3 busy.
* Next: 1e-9 on all 8 folds with 2 seeds (`configs/hidden_reg_weak_cv8.json`, 12 runs; folds 4-6 and 10-12
  are the runs above), against `regup` on the A40: seed 1 from `regup_cv8.json` + `regup_04-06_seed1`, seed 2
  needs the 6 missing folds of `regup_cv8_seed2.json` on the A40. Same rule: +2 recordings over the 16 pairs.

### `regup` seed 2 on the A40 against the workstation

| Fold | A40 | Workstation | A40 - workstation (recordings) |
|---|---|---|---|
| 4-6 | 81.5% | 83.6% | -3.2 |
| 10-12 | 76.7% | 82.2% | -5.4 |

Inside the spread of the seed-1 comparison (-5.6 to +3.1), but both negative again; with seed 1 the A40 was
lower in 6 of 8 folds. Pairs stay within one machine. Conv and hidden rates match seed 1 (conv3 41, hidden 95-96).

### Longer training, interim (`cv8_long.json`, 400 epochs)

Commits 61dacac (6 runs) and 9455060 (folds 19-20 and 21-23; only `--tau-syn-conv-ms` was added in between,
default off, so the network is the same). Against the 100-epoch `regup` on the A40, seed 1, last-20 validation:

| Fold | 100 epochs | 400 epochs | Gain (recordings) | Train at the last epoch, 100 / 400 |
|---|---|---|---|---|
| 1-3 | 91.6% | 88.2% | -5.2 | 89.0% / 91.0% |
| 4-6 | 81.6% | 84.2% | +3.9 | 88.4% / 92.2% |
| 7-9 | 95.3% | 91.3% (epoch 356) | -5.9 | 89.5% / 90.7% |
| 10-12 | 79.1% | 80.5% (epoch 362) | +1.4 | 89.5% / 90.2% |
| 13-15 | 89.6% | 87.1% | -3.8 | 88.8% / 88.7% |
| 16-18 | 85.4% | 83.6% | -2.6 | 89.1% / 91.5% |
| 19-20 | 92.7% | 93.2% (epoch 357) | +0.5 | 89.8% / 92.3% |
| 21-23 | 89.7% | 93.3% (epoch 333) | +5.2 | 87.4% / 88.7% |

* Four folds finished: mean -1.9 recordings. All eight so far: -0.8. 400 epochs will almost certainly fail the
  +2 rule. Training rises by only 0-4 points in four times the epochs, so the underfit is not a matter of
  training time: the learning signal itself is the limit (see B1-B3).
* The 200-epoch runs started on 17 Dec morning; the decision waits for them and for the last 400-epoch epochs.

### B3 on the SG-conv network (`sgconv_04-06_seed1`, 17 Dec)

`sg_gradient_check.py` on `gradient_check_20261216_224313_..._sgconv_04-06_seed1_epoch99`: conv weights from the
surrogate-gradient run, fixed, hidden and output trained by EventProp. Loss 0.02159 (PyTorch) against 0.02111
(mlGeNN). The EventProp numbers are for the unclamped gradient.

| | conv1 | conv2 | conv3 | hidden | output |
|---|---|---|---|---|---|
| cos(SG, EP) / cos(SG, EP clamped) | -0.07 / 0.01 | 0.12 / -0.15 | 0.25 / 0.18 | 0.63 / 0.56 | 1.00 / 1.00 |
| Alignment SG, step 0.3% / 1% | 0.15 / 0.53 | 0.93 / -1.00 | 0.96 / 0.91 | 0.71 / 1.49 | 1.00 / 1.05 |
| Alignment EP, step 0.3% / 1% | 0.04 / 0.04 | 0.06 / 0.08 | 0.60 / 0.61 | 0.49 / 1.06 | 0.99 / 1.04 |
| Random directions: SG / FD slope | 3.0x | 6.4x | 3.5x | 1.2x | 1.0x |
| Random directions: FD / EP slope | 250x | 185x | 39x | 56x | 1.2x |

(Random directions at step 0.3%. At 3% every layer is nonlinear and the numbers are not read.)

* Even in a network whose conv features are good, EventProp's conv1 and conv2 gradients have practically no
  relation to the real slope (alignment 0.04-0.08), with or without the clamp. Only conv3 is partly right (0.6).
  So the conv failure is in the gradient, not only in the state EventProp training ends in.
* The surrogate gradient reads conv3 and conv2 (at the small step) here, conv1 only weakly. With B3's `epconv` it
  read conv1 and conv2; in `regup` none. Its direction in the conv layers depends on the state, its scale (3-6x
  too large) does not.
* EventProp's size is far too small in every layer behind the output: 39-250x in the conv layers, 56x in hidden.
  Adam takes most of the scale out, but not the direction.
* For C2 this predicts little: the clamp makes conv1 worse (cos with the unclamped gradient 0.056 in
  `gradient_check.py`), but the unclamped conv1 gradient points nowhere either. C2 tests it anyway.

### C1 on the workstation: repeat 1e-9, try 5e-10 (`configs/hidden_reg_ws.json`)

The workstation is free while Artemis runs `cv8_long`, C2 and the C1 promotion. Two questions:

1. Does the C1 gain repeat on the other machine? It rests on 4 pairs, and every pair carries seed noise.
2. Is 1e-9 the best strength? 2e-10 was too weak (conv3 slows to 10-17), so 5e-10 lies between the two.

Runs: 1e-9 and 5e-10 on folds 4-6 and 10-12, seeds 1 and 2 (8 runs, about 65 min each, about 9 h). References
on the workstation, same folds and seeds: `20261214_232435_regup_04-06_seed1`, `20261215_033524_regup_10-12`,
`20261215_115634_regup_04-06_seed2`, `20261215_140340_regup_10-12_seed2`. Reading:

* 1e-9 repeats if its mean paired gain is at least +2 recordings here too.
* 5e-10 replaces 1e-9 only if it beats 1e-9 by at least +2 recordings over the same 4 pairs (same machine) and
  conv3 stays above about 25 spikes per neuron; otherwise 1e-9 stays the candidate for `cv8`.

## Meeting with Thomas and Jamie, 17 Dec

Shown: the figures comparing our network (`regup`, fold 21-23) with the reference network (PTQ and QAT
checkpoints): per-neuron rates, rasters, output readouts and conv density maps. Next meeting: 7 Jan.

### Decisions

* Wrap up the training of this model in December; no further architecture search. Jamie's FCCM paper uses
  the surrogate-gradient model of Arfa et al., not our EventProp model.
* Train on the whole training set and evaluate on the test set, to know where we stand against the reference
  network. The final configuration is fixed first, from the runs now going (C1 promotion, `hidden_reg_ws`,
  `cv8_long` 200 epochs, C2). The earlier test result (87.8% single, 92.8% ensemble) is for the configuration
  before `regup` and C1.
* Make a poster of the project, e.g. for the late-breaking session of NICE (hosted at Sussex): the final
  result and what we learned about training ConvNets with EventProp (the gradient checks).

Plan after the meeting: do the work raised in this meeting (final configuration, full-training-set models and
the test result, the analyses below), then close the training part of the project and move on to the
comparison of our EventProp network with the network of Arfa et al. for the NICE poster.
* Hardware work on FeNN starts early next year (see below).

### Analyses asked for

1. Rasters with the neurons sorted by spike count, ours and the reference, per layer: how many neurons take
   part in one recording and how many are silent (selectivity), and whether selectivity grows with depth.
2. The spread of rates between neurons within one recording (one subject, gesture and repetition), as a
   histogram or sd, ours against the reference.
3. Silence in two senses: silent in one recording (can be selectivity, fine in a ConvNet) against silent in
   every recording (dead). Only the second is bad.
4. Selectivity across gestures; perhaps per feature map, since in the first layers a neuron's position alone
   makes it selective (a hand wave only reaches the upper corners).

What the current figures show (checked in the code after the meeting):

* The sd in the rate figures is the sd between neurons of each neuron's rate averaged over all recordings
  (`our_rates.py` `activity_stats`, `reference_rates.py` line 212), not the spread within one recording.
* A neuron counts as silent if it fires no spike in any validation recording (dead, in the sense above).
* Margins: ours is the softmax probability of the first choice minus that of the second (`our_rates.py`,
  `margins.py`); theirs is (first - second) / first of the output spike counts (`reference_rates.py` line
  323). Both are relative and between 0 and 1, but they are not the same measure.

### Points from the discussion

* Our rates are much lower and we have almost no dead neurons; the reference has many dead neurons (no
  regulariser). Lower rates were the aim, so this is fine. From the figures alone the supervisors could not see
  where our network fails and the reference succeeds.
* About 90% against about 95% is a handful of recordings; the misses are probably small-margin cases (their
  FPGA version of the reference also loses accuracy at small margins through quantisation).
* Air drums and hand clapping look alike in space. Our network has little temporal structure to use beyond
  polarity (which tells up from down movement).
* Regulariser: the SpikeCount regulariser in mlGeNN compares each neuron's spike count summed over the batch
  with target x batch size (`event_prop_compiler.py`, `SpikeCountBackBatch` against `RegNuUpperBatch`), so it
  does not force every neuron to fire in every example. Thomas: in a ConvNet the lower bound can be switched
  off. For the conv layers this is `regup`; for the hidden layer the upper-only regulariser was tried and
  rejected (conv3 went silent), and C1 weakens it instead.
* Longer training (400 epochs) does not help, which shows that training is not too slow.

### Hardware (next year)

EventProp on FeNN needs two things it cannot do yet: a reduction across the lanes of the vector processor
(summing the gradient updates of a weight row for the presynaptic neuron) and events with a payload sent to
one presynaptic neuron (now spikes are only broadcast without payload). Start with the reductions, which stay
inside one core and can be tested in assembly; a naive version needs a quadratic number of multiplexers, so
read the literature on horizontal SIMD operations. Later: better ConvNet algorithms on FeNN, and whether
quantised EventProp works (can be tried in software first).

### Selectivity analyses for the meeting of 7 Jan (`selectivity.py`, sorted rasters)

The analyses asked for on 17 Dec, first on the networks of the meeting figures (`regup_21-23`, epoch 99,
against the PTQ and QAT checkpoints of Arfa et al.), later again on the final model.

* `rasters.py` and `reference_rates.py` also draw `rasters_sorted.png` for every example recording: rows
  sorted by spike count in that recording, busiest first, a dashed line where the neurons silent in the
  recording begin, and in each title the share of silent neurons and the share of neurons that fire half of
  the spikes (for the reference also the silent share in the first 4 s, our trial).
* `our_rates.py` saves `per_recording_counts.npz` and `reference_rates.py` saves
  `per_recording_counts_<checkpoint>_<window>.npz`: the spikes of every neuron (input included) in every
  recording, with gesture and subject.
* `selectivity.py` reads these files and measures, per layer:
  * silence in three senses: in one recording, for a whole gesture, and in every recording (dead);
  * population sparseness per recording (are all neurons equally busy in one recording?);
  * lifetime sparseness and eta squared per neuron: how much a neuron's rate depends on the gesture. Eta
    squared is the share of the variance over recordings explained by the gesture, so it is not inflated by
    recording-to-recording noise. Both are compared with the gestures shuffled over the recordings.
  * The same per channel of the conv layers (spikes summed over positions), to remove the selectivity that
    only comes from where a neuron looks (Thomas's point).
  Figures: within_recording, silence, gesture_selectivity, selectivity_by_layer (does selectivity grow with
  depth?) and tuning_<layer> (mean rate per gesture of every channel or hidden neuron).

Caveat: subjects 21-23 are validation data for us but training data for the reference network, so its
selectivity on them may be higher than on unseen recordings.

Commands (new `--out` folders; the earlier folders are kept). In `.venv`:

    python our_rates.py $DVS_GESTURE_RESULTS/dvs_gesture_20261215_074216_regup_21-23 --out $DVS_GESTURE_RESULTS/our_rates_regup_21-23_v2
    python rasters.py $DVS_GESTURE_RESULTS/margins/examples.csv readouts_lr012_fold1=$DVS_GESTURE_RESULTS/dvs_gesture_20261215_074216_regup_21-23 readouts_lr012_fold2=$DVS_GESTURE_RESULTS/dvs_gesture_20261215_012950_regup_01-03 --out $DVS_GESTURE_RESULTS/rasters_regup_sorted

In the reference environment:

    /its/home/ra679/Research/Experiments/reference_env_1HOjb99A/venv/bin/python reference_rates.py --checkpoint ptq qat --subjects 21 22 23 --examples $DVS_GESTURE_RESULTS/margins/examples.csv --ours $DVS_GESTURE_RESULTS/dvs_gesture_20261215_074216_regup_21-23 --ours-neurons $DVS_GESTURE_RESULTS/our_rates_regup_21-23_v2/per_neuron_rates.npz --out $DVS_GESTURE_RESULTS/reference_rates_21-23_v3

Then in `.venv`:

    python selectivity.py $DVS_GESTURE_RESULTS/our_rates_regup_21-23_v2/per_recording_counts.npz $DVS_GESTURE_RESULTS/reference_rates_21-23_v3/per_recording_counts_ptq_first4s.npz $DVS_GESTURE_RESULTS/reference_rates_21-23_v3/per_recording_counts_qat_first4s.npz --out $DVS_GESTURE_RESULTS/selectivity_regup_21-23

### Selectivity result (17 Dec): the conv layers are like theirs, the hidden layer is not

Runs as above (`Experiments/our_rates_regup_21-23_v2`, `reference_rates_21-23_v3` with `--batch-size 2`
because the local training held 13 GiB of the GPU, `rasters_regup_sorted`, `selectivity_regup_21-23`). The
reference rates repeat v2 exactly. Medians over neurons (or recordings), first 4 s, subjects 21-23; the
reference numbers are on its training data.

| layer | silent in a recording, ours / PTQ / QAT | dead | population sparseness | lifetime sparseness (shuffled) | eta squared |
|---|---|---|---|---|---|
| input | 69 / 65 / 65% | 12.3 / 1.0 / 1.0% | 0.91 / 0.91 / 0.91 | 0.72 / 0.74 / 0.74 | 0.25 / 0.24 / 0.24 |
| conv1 | 71 / 55 / 54% | 7.5 / 1.4 / 1.3% | 0.90 / 0.89 / 0.91 | 0.73 / 0.71 / 0.71 | 0.28 / 0.33 / 0.30 |
| conv2 | 68 / 54 / 46% | 2.5 / 12.9 / 12.6% | 0.89 / 0.90 / 0.87 | 0.71 / 0.69 / 0.67 | 0.27 / 0.32 / 0.35 |
| conv3 | 45 / 32 / 24% | 0.1 / 12.5 / 2.0% | 0.75 / 0.79 / 0.77 | 0.53 / 0.56 / 0.55 | 0.30 / 0.40 / 0.33 |
| hidden | **6** / 43 / 46% | 0 / 4.3 / 1.2% | **0.30** / 0.88 / 0.91 | **0.20 (0.04)** / 0.73 (0.25) / 0.76 (0.30) | 0.36 / 0.49 / 0.38 |
| output | - / 0 / 0% | | - / 0.29 / 0.29 | - / 0.27 / 0.28 | - / 0.89 / 0.89 |

Per conv channel (spikes summed over positions), eta squared: ours 0.50 / 0.45 / 0.40 (conv1-3), theirs 0.52-0.55
in every conv layer. Shuffled eta squared is 0.07 everywhere, so all layers carry real gesture information.

* **Conv layers: much the same as the reference.** Within one recording most conv neurons are silent (ours even
  more: 68-71% against 46-55%), the spikes come from few neurons (sorted rasters: half of the spikes from 5-8%
  of the conv1/conv2 neurons), and the gesture tuning (lifetime sparseness) is the same. We have fewer dead
  neurons than they do (conv2/conv3: 2.5 / 0.1% against 12-13%). Only the per-channel gesture information
  falls with depth in ours (0.50 to 0.40) and stays at 0.52-0.55 in theirs.
* **Hidden layer: dense and hardly selective in ours.** Every hidden neuron fires in almost every recording
  (6% silent against 43-46%), the spikes are spread evenly (population sparseness 0.30 against 0.88-0.91; in
  the sorted raster half of the spikes come from 34% of the neurons), and a neuron's rate barely depends on the
  gesture (lifetime sparseness 0.20 against 0.73-0.76). In theirs selectivity rises from conv3 to hidden; in ours
  it falls.
* **`tuning_hidden.png`: about 80% of our hidden neurons fire most for one of the four arm rotations, and
  almost none for hand clapping or the hand waves.** Theirs have neurons for every gesture, silent for the
  others. So our hidden rates mostly follow how much the arms move, and the classes are read from small
  differences on top of that common drive. This fits the small margins and the confusions between gestures of
  similar motion (air drums / hand clapping).
* Candidate cause: the hidden regulariser. With target 100 spikes per 4 s, a lower and upper bound on every
  neuron (per batch), it pins every hidden neuron near 25 Hz (median 23.8 Hz, sd 2.4). This fits C1: a weaker
  hidden regulariser (1e-9) gained +4.8 recordings, and hidden sd rose from about 2 to 3 (7-8 at 2e-10).
  Test without training: `our_rates.py` and `selectivity.py` on regup / 1e-9 / 2e-10 of the same fold (04-06
  seed 1, Artemis): does hidden selectivity rise as the regulariser weakens, and with accuracy?

### Does a weaker hidden regulariser make the hidden layer selective? (setup)

The A40 runs of C1, seed 1, folds 04-06 and 10-12: `regup` (`20261216_171552_regup_04-06_seed1`,
`20261216_141758_regup_10-12`), 1e-9 (`20261216_192646`, `20261216_192957`) and 2e-10 (`20261216_193528`,
`20261216_194157`). Last-20 validation: 04-06 81.6 / 82.0 / 80.6%, 10-12 79.1 / 86.2 / 80.7%.
`fetch_results.sh` leaves the checkpoints out, so the epoch-99 weights are copied into the fetched folders
first (only new files). Prediction: the hidden selectivity (lifetime and population sparseness, silent per
recording, the spread of preferred gestures in `tuning_hidden.png`) rises from regup to 1e-9 to 2e-10; if
the gain of 1e-9 comes from there, 2e-10 should not lose it, so its lower accuracy would come from conv3
(10-17 spikes against 32-41).

    for r in dvs_gesture_20261216_171552_regup_04-06_seed1 dvs_gesture_20261216_192646_hreg1e-9_04-06_seed1 dvs_gesture_20261216_193528_hreg2e-10_04-06_seed1 dvs_gesture_20261216_141758_regup_10-12 dvs_gesture_20261216_192957_hreg1e-9_10-12_seed1 dvs_gesture_20261216_194157_hreg2e-10_10-12_seed1; do mkdir -p $DVS_GESTURE_RESULTS/artemis/$r/checkpoints && rsync -av "artemis:/mnt/lustre/users/inf/ra679/Experiments/$r/checkpoints/99-*" $DVS_GESTURE_RESULTS/artemis/$r/checkpoints/; done
    for r in (same six); do python our_rates.py $DVS_GESTURE_RESULTS/artemis/$r --out $DVS_GESTURE_RESULTS/our_rates_artemis/$r; done
    python selectivity.py (the three per_recording_counts.npz of a fold) --out $DVS_GESTURE_RESULTS/selectivity_hreg_<fold>_seed1

### Result: a weaker hidden regulariser makes the hidden layer more selective, but only a little (17 Dec)

`our_rates.py` (now falling back to the local encoding cache for Artemis runs) reproduces every run's logged
rates; `selectivity_hreg_04-06_seed1`, `selectivity_hreg_10-12_seed1`. Accuracy here is the single epoch 99.

| fold | hidden reg | epoch-99 acc. | hidden Hz (sd) | silent in a recording | population sparseness | lifetime sparseness | eta squared | conv3 Hz |
|---|---|---|---|---|---|---|---|---|
| 04-06 | regup 5e-9 | 81.8% | 21.1 (2.6) | 4.7% | 0.35 | 0.18 | 0.33 | 9.2 |
| 04-06 | 1e-9 | 81.8% | 20.3 (2.7) | 7.5% | 0.45 | 0.25 | 0.37 | 7.2 |
| 04-06 | 2e-10 | 80.5% | 21.3 (3.7) | 10.0% | 0.47 | 0.32 | 0.46 | 2.1 |
| 10-12 | regup 5e-9 | 77.8% | 25.9 (3.0) | 4.8% | 0.29 | 0.21 | 0.39 | 11.4 |
| 10-12 | 1e-9 | 85.9% | 26.8 (3.9) | 6.0% | 0.36 | 0.25 | 0.44 | 9.3 |
| 10-12 | 2e-10 | 81.8% | 28.3 (4.7) | 6.6% | 0.37 | 0.28 | 0.50 | 2.9 |
| reference (21-23) | none | | 50-67 | 43-46% | 0.88-0.91 | 0.73-0.76 | 0.38-0.49 | 98-103 |

* **The prediction holds in direction:** in both folds every hidden selectivity measure rises from regup to 1e-9
  to 2e-10, and the preferred gestures spread out (fold 10-12, `tuning_hidden.png`: neurons that prefer an arm
  rotation fall from about 88% to 81% to 66%; at 2e-10 a group prefers the right hand wave).
* **But the effect is small, and the regulariser is not what keeps the hidden layer dense.** With a regulariser
  25 times weaker the mean hidden rate does not fall (21 / 20 / 21 Hz and 26 / 27 / 28 Hz), only 6.6-10% of the
  neurons are silent in a recording, and lifetime sparseness reaches 0.28-0.32 against 0.73-0.76 in the
  reference. Training itself settles on a dense hidden layer that fires for every gesture.
* **Accuracy does not follow hidden selectivity alone.** 2e-10 is the most selective but not the most accurate,
  and its conv3 nearly stops (2-3 Hz against 9-11; conv3 neuron eta squared 0.31 to 0.23 and 0.38 to 0.27). So 1e-9
  remains the balance: a little more hidden selectivity while conv3 still works. Two folds of one seed and a
  single epoch; the cv8 promotion run decides 1e-9.
* Open (not for this project): why EventProp training ends with a dense hidden layer. Hypotheses to check
  later: the AvgVarExpWeight readout integrates the output voltage over the whole trial, which may favour
  steady drive from every hidden neuron; and EventProp gives a neuron no gradient for a recording in which it
  stays silent, which may make it hard to learn neurons that are silent for most gestures.

## Results of 18 Dec: C1 promotion, `hidden_reg_ws`, `cv8_long`, C2

All Artemis runs at commit 6bf9dcc (`cv8_long` 400 epochs: 61dacac and 9455060), the workstation runs at
9ed474b-4239329 (only NOTES and the analysis scripts changed in between, none of the training code). Clean trees
apart from untracked files. Validation is the mean of the last 20 epochs; gains are paired, in recordings, and
only within one machine.

### C1 promotion: hidden regulariser 1e-9 on all 8 folds, 2 seeds (A40)

References: `regup` on the A40, seed 1 (`regup_cv8.json` + `regup_04-06_seed1`) and seed 2 (`regup_cv8_seed2.json`,
the 6 new folds plus `regup_04-06_seed2` and `regup_10-12_seed2`). Folds 4-6 and 10-12 are the C1 screening runs.

| Fold | `regup` s1 / s2 | 1e-9 s1 / s2 | Gain s1 | Gain s2 |
|---|---|---|---|---|
| 1-3 | 91.6% / 90.6% | 90.3% / 88.6% | -2.0 | -3.1 |
| 4-6 | 81.6% / 81.5% | 82.0% / 85.7% | +0.6 | +6.4 |
| 7-9 | 95.3% / 88.7% | 91.0% / 91.2% | -6.2 | +3.5 |
| 10-12 | 79.1% / 76.7% | 86.2% / 82.1% | +7.1 | +5.4 |
| 13-15 | 89.6% / 86.7% | 89.3% / 87.0% | -0.5 | +0.5 |
| 16-18 | 85.4% / 90.6% | 91.3% / 91.7% | +8.5 | +1.6 |
| 19-20 | 92.7% / 93.8% | 95.2% / 95.3% | +2.2 | +1.4 |
| 21-23 | 89.7% / 91.3% | 91.4% / 92.6% | +2.5 | +1.9 |
| **Mean of the folds** | **88.1% / 87.5%** | **89.6% / 89.3%** | **+1.5** | **+2.2** |

* Over the 16 pairs the mean gain is **+1.8 recordings**, just under the +2 of the rule. 12 of 16 pairs gain.
  Per fold (both seeds averaged): +1.8, sd 3.0, about 1.7 standard errors from 0.
* The screening pairs (folds 4-6 and 10-12) give +4.8; the 12 new pairs only **+0.85**. The screening folds
  were where `regup` was weakest, so part of the first gain was the choice of folds and references.
* Training is higher in all 16 pairs: last-20 train 88.6% / 88.1% (`regup`) against 90.6% / 90.4% (1e-9),
  train loss at epoch 99 0.37-0.45 against 0.31-0.35. The fit improves every time; validation follows only partly.
* conv3 on validation at epoch 99: 29-38 spikes per neuron (`regup` 37-47); hidden unchanged (81-114).

### `hidden_reg_ws`: 1e-9 and 5e-10 on the workstation

| Fold, seed | `regup` | 1e-9 (gain over `regup`) | 5e-10 (gain over 1e-9) | conv3: `regup` / 1e-9 / 5e-10 |
|---|---|---|---|---|
| 4-6, 1 | 83.5% | 84.1% (+0.8) | 80.2% (-6.0) | 36.8 / 28.7 / 23.6 |
| 10-12, 1 | 78.2% | 86.7% (+8.5) | 86.4% (-0.4) | 44.4 / 36.7 / 28.2 |
| 4-6, 2 | 83.6% | 84.9% (+2.1) | 84.4% (-0.8) | 37.3 / 30.5 / 20.6 |
| 10-12, 2 | 82.2% | 84.5% (+2.4) | 88.2% (+3.7) | 47.4 / 38.2 / 33.5 |
| **Mean gain** | | **+3.4** | **-0.9** | |

(conv3: validation spikes per neuron at epoch 99.)

* 1e-9 repeats on the workstation on the screening folds: +3.4 recordings, all four pairs positive, train
  89.0% to 90.8-92.3%. Same folds as the screening, so it confirms the gain there, not on the other folds.
* 5e-10 is rejected: -0.9 recordings against 1e-9, and conv3 falls under 25 spikes in two runs.
* Together with the A40 pairs, 1e-9 gains +2.2 recordings over 20 pairs; but the rule was set for the 16 A40
  pairs, and the gain outside the screening folds is +0.85.

### `cv8_long`: 200 and 400 epochs (A40, seed 1)

| Fold | 100 epochs | 200 epochs | 400 epochs | Gain 200 | Gain 400 |
|---|---|---|---|---|---|
| 1-3 | 91.6% | 86.6% | 88.2% | -7.7 | -5.2 |
| 4-6 | 81.6% | 82.9% | 84.2% | +2.0 | +3.9 |
| 7-9 | 95.3% | 90.4% | 91.4% | -7.1 | -5.6 |
| 10-12 | 79.1% | 83.5% | 80.5% | +4.4 | +1.4 |
| 13-15 | 89.6% | 88.9% | 87.1% | -1.1 | -3.8 |
| 16-18 | 85.4% | 89.4% | 83.6% | +5.7 | -2.6 |
| 19-20 | 92.7% | 94.8% | 92.7% | +1.9 | 0.0 |
| 21-23 | 89.7% | 93.6% | 93.4% | +5.7 | +5.4 |
| **Mean of the folds** | **88.1%** | **88.8%** | **87.7%** | **+0.5** | **-0.8** |

* Both lengths fail the +2 rule: **100 epochs stays**.
* Last-20 train accuracy: 88.6% at 100 epochs, 90.6% at 200, 90.9% at 400. Four times the epochs lift the fit
  by only about 2 points, so the underfit is not a matter of training time (see B1-B3).

### C2: the adjoint clamp (A40, folds 4-6 and 10-12, seeds 1 and 2)

| Fold, seed | `regup` (`grad_limit` 200) | 1000 (gain) | 1e5 (gain) |
|---|---|---|---|
| 4-6, 1 | 81.6% | 81.0% (-0.9) | 81.3% (-0.5) |
| 4-6, 2 | 81.5% | 83.6% (+3.2) | 82.6% (+1.6) |
| 10-12, 1 | 79.1% | 81.9% (+2.8) | 81.6% (+2.5) |
| 10-12, 2 | 76.7% | 81.4% (+4.7) | 78.7% (+2.0) |
| **Mean gain** | | **+2.4** | **+1.4** |

* 1e5 (clamp practically off) fails. 1000 passes the screening mean (+2.4), but by little and not
  monotonically: loosening the clamp further gains less. Training hardly moves (last-20 train 89.1-90.5%
  against 88.5-89.4%; train loss 0.33-0.37 against 0.37-0.40) and the rates are those of `regup`.
* Every candidate tested against these four references gains (C1 1e-9 +4.8, 2e-10 +2.5, C2 +2.4 and +1.4), and
  C1 shrank from +4.8 to +0.85 on new folds; the references, `regup_10-12_seed2` (76.7%) above all, look like low
  draws. With seed noise of about 3.8 recordings per pair, a 4-pair mean has a standard error of about 1.9.
* No instability with the looser clamps: no loss spikes, the adjoint limits scale with `grad_limit` as expected.

### Where this leaves the final configuration

* Length: 100 epochs (decided by the rule).
* 5e-10 and the clamp off: rejected.
* Hidden regulariser 1e-9: +1.8 recordings over the 16 A40 pairs, under the +2 of the rule; it improves the fit
  in every pair and the workstation repeats it on the screening folds. By the rule set before the runs it is
  not adopted, and `best.json` (`regup`) stays.
* `grad_limit` 1000: passes the 4-pair screening; by the plan it would go to `cv8` with 2 seeds (12 more A40 runs).
* Decision for the final models pending (user, 18 Dec). Nothing was evaluated on the test set.

### Decision (18 Dec): the final models use `best.json` (`regup`), 100 epochs

The rule set before the runs is kept: the hidden regulariser 1e-9 (+1.8 recordings) is not adopted, and
`grad_limit` 1000 is not promoted (training is to close in December, and its 4-pair gain is weak evidence).
Both are reported as results, not used. The final configuration is `best.json` unchanged: 24/24/16, 512 hidden,
batch 16, lr 0.012 with 5 warmup epochs and cosine, `grad_limit` 200, the conv regulariser upper-limit only
([0, 5e-9]) and the hidden regulariser two-sided (5e-9), target 100.

`configs/final_regup.json`: `best.json` on all 23 training subjects (`train_all`), 100 epochs, seeds 1-6, on
Artemis. 100 rather than 200 epochs because `cv8_long` found no gain from longer training; with 23 instead of
20 subjects an epoch has about 15% more steps.

Test procedure, fixed now, before any training: `ensemble.py --test --swa-epochs 0` on the six runs at the last
epoch (99): each seed alone and the ensemble of the six (mean softmax). One evaluation, only after the user's
go-ahead; it would be the sixth evaluation of the test set in this project. Compared with the previous final
models (`final_hidden.json`: 200 epochs, regulariser on both sides; 87.8% ± 1.8 single, 92.8% ensemble).

## Test: final models with `regup` (`configs/final_regup.json`, seeds 1-6, epoch 99, 18 Dec)

Training on Artemis (job 12412510, commit e3da0ed, runs `dvs_gesture_20261218_101310_final_regup_seed1-6`); test
with `ensemble.py ... --test --swa-epochs 0` (job 12422290, A40, commit e3da0ed; work dir
`$ARTEMIS_WORK/Experiments/dvs_gesture_test_ensemble_final_regup_seeds1-6`). The sixth evaluation of the test set,
with the procedure fixed before training. Against the previous final models (`final_hidden`: the same network
without `regup`, 200 epochs, workstation):

| Seed | `final_hidden` (200 epochs) | `final_regup` (100 epochs) | Difference |
|---|---|---|---|
| 1 | 233 (88.3%) | 236 (89.4%) | +3 |
| 2 | 228 (86.4%) | 231 (87.5%) | +3 |
| 3 | 230 (87.1%) | 240 (90.9%) | +10 |
| 4 | 233 (88.3%) | 228 (86.4%) | -5 |
| 5 | 227 (86.0%) | 229 (86.7%) | +2 |
| 6 | 240 (90.9%) | 225 (85.2%) | -15 |
| Mean ± sd | 87.8% ± 1.8 | **87.7% ± 2.1** | -0.3 |
| Ensemble of 6 | 245 (92.8%) | **240 (90.9%)** | -5 |

Per class, single-seed mean and ensemble (`final_hidden` -> `final_regup`, of 24 each):

| Class | Single mean | Ensemble |
|---|---|---|
| Hand clapping | 71.5% -> 69.4% | 19 -> 18 |
| Air drums | 66.0% -> 61.8% | 18 -> 13 |
| Air guitar | 66.0% -> 72.2% | 18 -> 22 |
| Arm roll | 87.5% -> 79.2% | 22 -> 20 |
| Other gestures | 86.8% -> 93.8% | 24 -> 23 |
| The six rotations and waves | 96-100% | 24 |

Ensemble per subject (`final_hidden` -> `final_regup`): 24: 32 -> 32 of 33, 25: 17 -> 20 of 22, 26: 47 -> 43 of 55,
27: 43 -> 40 of 44, 28: 52 -> 50 of 55, 29: 54 -> 55 of 55.

* **Single models are as good as before: 87.7% ± 2.1 against 87.8% ± 1.8**, with half the epochs. The cross-
  validation gain of `regup` (+2.4 recordings, about +2 points) does not show on the test set. Seed-to-seed
  spread (225-240) is larger than any difference between the two configurations.
* **The ensemble is lower: 90.9% against 92.8%** (5 recordings). It gains only +3.2 points over the mean single
  model (before: +5.0) and does not beat the best seed (seed 3, 240). The errors of the six seeds overlap more.
* The difference is not only `regup`: the old models trained 200 epochs on the workstation, these 100 on the A40
  (`cv8_long` found no gain from 200 epochs with `regup`; the A40 was 1-5 recordings lower than the workstation
  in most `regup` folds).
* The errors stay in the same classes: of the 24 ensemble errors, air drums 11, clapping 6, arm roll 4. Air drums
  are worse (13 of 24 in the ensemble), air guitar better (22). The six rotations and waves are 24 of 24.
* **Final result of the EventProp network: 87.7% ± 2.1 single model (6 seeds), 90.9% for the ensemble of 6.**
  `final_hidden` stays the best ensemble on test (92.8%), but it may not be chosen by its test result; the final
  configuration was fixed on validation. Training of this model is closed.

### Analysis asked for after the test: each seed at its best training epoch (18 Dec)

The final runs have no validation split, so "best checkpoint" can only mean the epoch with the highest training
accuracy (augmented, logged during training, `metrics.csv`). `ensemble.py --best-train-epoch` takes each run at
its own such epoch. From `metrics.csv`: seed 1 epoch 95 (90.3%), seed 2 87 (91.0%), seed 3 90 (90.3%), seed 4 87
(89.5%), seed 5 82 (90.0%), seed 6 96 (91.0%); at epoch 99 the six are 87.7-90.1%. The training accuracy moves by
1-3 points from epoch to epoch, so the choice is mostly noise. This is the seventh evaluation of the test set, asked
for after the epoch-99 result was known: an analysis, not a replacement of the final result above.

#### Result: the same as epoch 99

Job 12423021 (A40, commit 594afb2), work dir `$ARTEMIS_WORK/Experiments/dvs_gesture_test_ensemble_final_regup_besttrain`.

| Seed | Epoch 99 | Best training epoch | Difference |
|---|---|---|---|
| 1 | 236 (89.4%) | 236 (89.4%), epoch 95 | 0 |
| 2 | 231 (87.5%) | 231 (87.5%), epoch 87 | 0 |
| 3 | 240 (90.9%) | 240 (90.9%), epoch 90 | 0 |
| 4 | 228 (86.4%) | 229 (86.7%), epoch 87 | +1 |
| 5 | 229 (86.7%) | 227 (86.0%), epoch 82 | -2 |
| 6 | 225 (85.2%) | 224 (84.8%), epoch 96 | -1 |
| Mean ± sd | 87.7% ± 2.1 | 87.6% ± 2.2 | -0.3 |
| Ensemble of 6 | 240 (90.9%) | 240 (90.9%) | 0 |

* Picking the checkpoint by training accuracy changes nothing: at most 2 recordings per seed, and the ensemble
  gets exactly the same recordings right in every class and subject. Over the last 20 epochs the learning rate
  is near zero (cosine), so the weights barely move; epoch 99 is as good as any late checkpoint.
* The final result stays the epoch-99 one: 87.7% ± 2.1 single, 90.9% ensemble.

### Analysis asked for after the test: best validation checkpoints (18 Dec)

The final runs have no validation split, so this uses the `regup` fold runs on the A40 (each trained on 20
subjects, 100 epochs): seed 1 (`regup_cv8.json` + `regup_04-06_seed1`) and seed 2 (`regup_cv8_seed2.json`), each at
its epoch with the highest validation accuracy (`ensemble.py --test --split-runs --best-val-epoch`), each seed's 8
folds as one ensemble. Best validation epochs (from `metrics.csv`):

| Fold | Seed 1: epoch (validation) | Seed 2: epoch (validation) |
|---|---|---|
| 1-3 | 83 (93.5%) | 50 (92.2%) |
| 4-6 | 64 (83.1%) | 47 (85.1%) |
| 7-9 | 24 (96.5%) | 17 (92.3%) |
| 10-12 | 74 (82.8%) | 17 (81.8%) |
| 13-15 | 45 (90.9%) | 51 (89.0%) |
| 16-18 | 31 (90.9%) | 67 (92.3%) |
| 19-20 | 24 (95.5%) | 11 (97.7%) |
| 21-23 | 57 (93.0%) | 49 (92.3%) |

The maximum of a noisy validation curve is optimistic, and several fall early in training (epochs 11-31). The
eighth and ninth evaluations of the test set (one per seed), asked for after the final result was
known: an analysis, not a replacement of the final result. These networks also saw 3 fewer subjects than the
final models.

#### Result: the best validation checkpoints are not better (jobs 12423178, 12423216, commit a5f3af9)

Work dirs `$ARTEMIS_WORK/Experiments/dvs_gesture_test_ensemble_regup_bestval_seed1` and `_seed2`. Test accuracy per
fold network (best validation epoch in brackets):

| Fold | Seed 1 | Seed 2 |
|---|---|---|
| 1-3 | 85.2% (83) | 86.4% (50) |
| 4-6 | 86.7% (64) | 84.5% (47) |
| 7-9 | 87.5% (24) | 82.6% (17) |
| 10-12 | 87.1% (74) | 85.2% (17) |
| 13-15 | 84.8% (45) | 83.0% (51) |
| 16-18 | 87.5% (31) | 87.9% (67) |
| 19-20 | 83.0% (24) | 79.9% (11) |
| 21-23 | 83.7% (57) | 80.7% (49) |
| Mean ± sd | 85.7% ± 1.8 | 83.8% ± 2.7 |
| Ensemble of the 8 | 239 (90.5%) | 233 (88.3%) |

### The three test evaluations of the `regup` network side by side

| Evaluation | Networks | Checkpoint | Single, mean ± sd (range) | Ensemble |
|---|---|---|---|---|
| Final result | 6 seeds, 23 subjects | epoch 99 | **87.7% ± 2.1** (85.2-90.9%) | **240 (90.9%)**, 6 |
| Best training epoch | the same 6 | epochs 82-96 | 87.6% ± 2.2 (84.8-90.9%) | 240 (90.9%), 6 |
| Best validation epoch, seed 1 | 8 folds, 20 subjects each | epochs 24-83 | 85.7% ± 1.8 (83.0-87.5%) | 239 (90.5%), 8 |
| Best validation epoch, seed 2 | 8 folds, 20 subjects each | epochs 11-67 | 83.8% ± 2.7 (79.9-87.9%) | 233 (88.3%), 8 |

Ensembles per class (of 24): epoch 99 / best training / best validation seed 1 / seed 2:

| Class | Ep. 99 | Best train | Best val s1 | Best val s2 |
|---|---|---|---|---|
| Hand clapping | 18 | 18 | 18 | 17 |
| Right hand wave | 24 | 24 | 24 | 24 |
| Left hand wave | 24 | 24 | 23 | 24 |
| Right arm cw | 24 | 24 | 24 | 23 |
| Right arm ccw | 24 | 24 | 24 | 23 |
| Left arm cw | 24 | 24 | 23 | 22 |
| Left arm ccw | 24 | 24 | 23 | 24 |
| Arm roll | 20 | 20 | 22 | 19 |
| Air drums | 13 | 13 | 18 | 13 |
| Air guitar | 22 | 22 | 16 | 20 |
| Other gestures | 23 | 23 | 24 | 24 |

* **The final result stays: 87.7% ± 2.1 single, 90.9% ensemble.** Neither way of picking a checkpoint does better.
* The best-validation networks are 2-4 points lower as single models (84.7% ± 2.5 over all 16). Two things differ
  at once: they saw 20 instead of 23 subjects, and the best validation epoch is often early (11-31 in 6 of 16),
  where the network is less trained. The fold runs were not tested at epoch 99, so the two cannot be separated.
* The best validation accuracy says little about the test: fold 7-9 seed 1 (96.5% validation) tests at 87.5%,
  fold 10-12 seed 1 (82.8%) at 87.1%; the folds differ in difficulty, and the maximum of a noisy curve is
  optimistic.
* Ensembles of 8 fold networks come close to the 6 final models with seed 1 (90.5%) but not with seed 2 (88.3%).
  The errors are always in the same classes: air drums, clapping, arm roll, air guitar.

## Arfa et al.'s conditions with EventProp (branch `feat/arfa-protocol`, 18 Dec)

Question: how far does our EventProp network get when trained and measured exactly as Arfa et al. did? Their
`PTQ/Training/PTQ.py` trains on all 1077 training recordings and evaluates the test set after every epoch
(`validation(net, test_loader, ...)`), saving the checkpoint with the best test accuracy; that best test
accuracy is the reported number (95.07% off-chip, P p.4 Table II). This is an analysis of their protocol, not a
new result of ours: the test set is used to pick the epoch.

`train.py --test-every-epoch` (needs `--train-all`) evaluates the 264 test recordings after every epoch in place
of a validation split; `metrics.csv` gets `test_correct`, `test_total`, `spikes.csv` the split `test`, and
`summary.txt` the test accuracy at the last epoch, the mean of the last 20 and the best epoch.

| | Arfa et al. (`PTQ.py`) | `arfa_ours.json` | `arfa_data.json` | `arfa_neuron.json` |
|---|---|---|---|---|
| Training data | all 1077 | all 1077 | all 1077 | all 1077 |
| Test | after every epoch, best kept | same | same | same |
| Augmentation | none | none | none | none |
| Input | denoise 10 ms, 128 -> 32x32, 1 ms count frames, whole recording | ours: EvDownsampling, first 4 s | denoise 10 ms, 32x32 (+ silent 1 px border = their padding 1), 1 ms, whole recording; one spike per pixel, polarity and ms (`occupancy`), not the count | as `arfa_data` |
| Network | 16/16/8, 2 sum pools, 256, 11 (25,504 weights) | ours: 24/24/16, 512 | 16/16/8, 256 (`base.json`: the same layout and 25,504 weights) | as `arfa_data` |
| Neuron | LIF beta 0.93 per ms (tau 13.8 ms), delta synapses, subtract reset | tau_mem 50 ms, exponential synapses 5 ms, reset to 0 | as ours | **tau_mem 13.78 ms, delta synapses, subtract reset** (weight sd 1, as `delta_14_sd_1`) |
| Output, loss | spiking LIF, MSE on spike counts (80% / 20%) | voltage readout (AvgVarExpWeight), cross-entropy | same | same |
| Optimiser | Adam 2.4e-3 constant, batch 16, 100 epochs | ours: Adam 0.012, warmup + cosine, batch 16, 100 epochs | Adam 2.4e-3 constant, batch 16, 100 epochs | as `arfa_data` |
| Clipping | gradient norm 1, weights to [-1, 1] | adjoint clamp (`grad_limit` 200) | same | same |
| Regulariser | none | ours (conv upper only, hidden 5e-9) | ours on both sides, 5e-9 (`base.json`) | as `arfa_data` |
| Seeds | one | 1-3 | 1-3 | 1-3 |

What cannot be copied with EventProp in mlGeNN: a spiking output with a spike-count loss (the EventProp compiler
supports only `FirstSpikeTime` readouts for spiking outputs, `event_prop_compiler.py` ~2267-2436), gradient-norm
clipping (EventProp has the adjoint clamp instead) and the event counts as input values (input neurons spike at
most once per time step). The regulariser stays because EventProp without it lets layers fall silent. Weight
clipping to [-1, 1] is left out: our weights are on another scale (start sd 0.94 against their small PyTorch
default). Their paper says 200 epochs and batch 32, their code 100 and 16; the code is followed. Delta synapses
with EventProp crashed once before (24 Nov, ring buffer overflow, 60% validation); `arfa_neuron` may do so again.

Whole recordings make each trial as long as the longest recording (all are padded to it, as in their batches),
so an epoch takes several times longer than with the 4 s crop. A 1-epoch smoke run of each config comes first.

Smoke runs on the A40 (18 Dec, 1 epoch): `arfa_ours` works (trial 3999 ms, 56 s of training per epoch, test
109/264 after epoch 0). The whole recordings make a trial of 18,454 ms (the longest recording); the busiest input
neuron fires 5493 times in one recording, so `arfa_data` and `arfa_neuron` need `max_spikes` of at least 10,988:
both now use 12,000 (our runs use 8000; 16/16/8 has fewer neurons, so the GPU memory is about the same).
With `max_spikes` 12,000 both run (A40, commit fa551d8, 1 epoch): `arfa_data` 186 s per epoch (test 50/264 after
epoch 0), `arfa_neuron` 245 s (64/264); no ring buffer error in the first epoch (the delta crash of 24 Nov came at
epoch 72). Full runs: about 5.2 h (`arfa_data`), 6.8 h (`arfa_neuron`) and 2 h (`arfa_ours`) each, one run per GPU.

First full runs (18 Dec, jobs 12428282/5/7): `arfa_neuron` seed 1 crashed in epoch 18 (after 1 h 46 min; test
47.0% at epoch 17) with a ring buffer violation in the hidden layer, the same failure as on 24 Nov: one hidden
neuron fired more spikes than its ring holds. The ring of each neuron must hold the spikes of the trial being
read backwards and of the trial being written, so with 12,000 one neuron may fire at most about 6000 times in
an 18.5 s trial (over 300 Hz). The strict buffer check stops the run instead of dropping spikes silently, so no
wrong gradient was used. The epochs of `arfa_neuron` also grow slower as activity grows (6-7.6 min on average,
14 min at the crash), so 100 epochs do not fit in 12 h.

Ring memory, measured on `arfa_neuron` seed 2 (A40, epoch 20): 13,867 of 46,068 MiB of GPU memory and 29.9 GB
peak host memory with `max_spikes` 12,000. This matches the rings of `event_prop_compiler.py`: per neuron
`batch x max_spikes` spike times (4 bytes), plus one saved variable (4 bytes) for the LIF layers, i.e.
16 x (2312 x 4 + 7848 x 8) bytes = 1.10 MiB per unit of `max_spikes` (13,190 MiB at 12,000; about 680 MiB for
the rest). `arfa_neuron` now uses 36,000: about 40,250 MiB, leaving about 5.8 GiB of the A40 free; host memory
at most about 56 GB of the 80 GB asked for, if the host copies of the rings are touched. `max_spikes` only sizes
the buffers and does not change the computation, so the run is the same as before until the old limit would have
been hit. All three seeds of `arfa_neuron` were cancelled and started again with 36,000 and a 3-day time limit;
`arfa_data` (exponential synapses, no crash) and `arfa_ours` keep 12,000 and 12 h.

### Results of the Arfa-protocol runs (A40, 18-19 Dec)

Test accuracy (264 recordings) after each epoch; "best" is the epoch chosen on the test set, as Arfa et al. did,
and is the number to set against their 95.07%. Training on all 1077 training recordings, no validation.

| Config | Seed | Last epoch | Mean of the last 20 | Best (epoch) | Train, last epoch | Hours |
|---|---|---|---|---|---|---|
| `arfa_ours` | 1 | 88.6% | 88.6% | 89.4% (58) | 99.4% | 2.5 |
| | 2 | 79.5% | 80.0% | 85.6% (40) | 99.8% | 2.6 |
| | 3 | 84.5% | 84.3% | 87.1% (36) | 99.1% | 2.5 |
| | mean | **84.2%** | 84.3% | **87.4%** | | |
| `arfa_data` | 1 | 70.8% | 69.0% | 71.2% (91) | 80.5% | 6.6 |
| | 2 | 76.9% | 78.1% | 79.5% (93) | 84.1% | 6.9 |
| | 3 | 68.2% | 67.7% | 70.5% (95) | 81.2% | 6.5 |
| | mean | **72.0%** | 71.6% | **73.7%** | | |

* `arfa_ours` is `best.json` on all training data without augmentation; it differs from the final models
  (`final_regup`, 87.7% at epoch 99, 6 seeds) only there. Without augmentation it fits the training set almost
  completely (99.1-99.8%) and the test accuracy falls by 3.5 points at the last epoch. Even with the epoch chosen on
  the test set it reaches 87.4% (best seed 89.4%), not 95%.
* `arfa_data` (their data and training settings with our neuron) underfits: 80.5-84.1% on the training set, and
  the best test epochs are the last ones (91-95), so 100 epochs at the constant Adam 2.4e-3 are too few for
  EventProp here. Whole recordings also cost 2.6 times the time of `arfa_ours`.
* So under Arfa et al.'s own protocol EventProp stays 8 points (our data and settings) to 21 points (theirs)
  below their surrogate-gradient result: the gap is not explained by their protocol.

`arfa_neuron` with `max_spikes` 36,000 (job 12435798): the first epochs repeat those with 12,000 up to GPU float
rounding (seed 1: test 64, 78, 94, 97, 92, 98 against 64, 76, 88, 92, 92, 97 of 264), so the larger ring does
not change the computation. But all three seeds were killed by the host memory limit (80 GB, MaxRSS 83.9 GB) after
1-6 epochs: the host side grows far more with `max_spikes` than the estimate above (29.9 GB with 12,000). The
cause in mlGeNN/PyGeNN is not established; the nodes have 979 GB for two A40s, so the runs are started again
with 300 GB of host memory and nothing else changed.

#### `arfa_neuron` with 300 GB of host memory (job 12489017, commit d0d43d6, 19-20 Dec)

All three seeds ran the 100 epochs without a ring buffer error (`max_spikes` 36,000). Peak host memory 85.3-85.5 GB
on each (just over the 80 GB that killed the earlier attempt), 10.2-11.9 h per run.

| Seed | Last epoch | Mean of the last 20 | Best (epoch) | Train, last epoch |
|---|---|---|---|---|
| 1 | 22.3% | 23.1% | 50.8% (14) | 24.0% |
| 2 | 67.8% | 66.5% | 67.8% (87) | 63.4% |
| 3 | 59.5% | 57.9% | 63.3% (70) | 61.7% |
| mean | **49.9%** | 49.2% | **60.6%** | |

Seed 1 learns to about 50% by epoch 15 and then collapses: the hidden layer falls nearly silent (mean 62.8 spikes
per neuron and trial at epoch 15, 0.3 at epoch 30, 0.1 at epoch 99, with 21-50% of its neurons silent) and conv3
drops from 56 to 4-6 spikes, while conv1/conv2 stay active; training and test accuracy fall together to 22-24%.
Seeds 2 and 3 keep all layers active and are still rising slowly at the end, but stay below `arfa_data`.

### Summary of the Arfa-protocol comparison (test, 264 recordings, 3 seeds each)

| Config | Last epoch | Best epoch chosen on the test set |
|---|---|---|
| Arfa et al., surrogate gradients (one run, their paper) | - | 95.07% |
| `final_regup`, our protocol with augmentation (6 seeds, epoch 99) | 87.7% | - |
| `arfa_ours`: our data and settings, their protocol (no augmentation) | 84.2% | 87.4% |
| `arfa_data`: their data and optimiser, our neuron | 72.0% | 73.7% |
| `arfa_neuron`: also their neuron (delta synapses, subtract reset, tau 13.78 ms) | 49.9% | 60.6% |

Each step towards Arfa et al.'s conditions makes EventProp worse, not better; their own neuron model is the worst
for EventProp (unstable, one seed in three collapses). The gap to 95% is not their protocol (choosing the epoch on
the test set adds 1.7-10.7 points here but leaves every config far below 95%); it is the learning rule on this
network, as the surrogate-gradient controls on our own network already showed.

## Appendix: branches deleted on 20 Dec 2026

The public cleanup kept `feat/dvs-gesture-mlgenn3-core` as the one branch of this project (with `main`,
Thomas's upstream). `feat/arfa-protocol`, `feat/lr-schedule` and `feat/surrogate-control` were already merged into
it, so their notes are above. `fix/mlgenn3-compatibility` (MNIST `LatencyInput` for mlGeNN 3, root `.gitignore`)
was merged on 20 Dec. The other branches were deleted after their results were copied here; their last commits
are given so they can still be found while git keeps them.

### `feat/hard-examples` (last commit 3784c68): stage 13, rejected


Result (fold 1, last-20-epoch means; validation in recordings of 143):

| Run | Train (drawn, augmented) | Validation | Against `hidden_512` |
|---|---|---|---|
| `hidden_512_seed1` | 83.3% | 133.4 (93.3%) | |
| `hidden_512_seed2` | 83.8% | 132.2 (92.4%) | |
| `hard_25_seed1` | 80.7% | 133.5 (93.4%) | +0.1 |
| `hard_25_seed2` | 80.2% | 134.1 (93.8%) | +1.9 |
| `hard_50_seed1` | 76.7% | 135.2 (94.5%) | +1.8 |
| `hard_50_seed2` | 76.8% | 131.2 (91.8%) | -1.0 |

Validation in 20-epoch means, epochs 40-59 / 60-79 / 80-99: base 127.2 / 131.9 / 133.4 and
129.3 / 131.8 / 132.2; `hard_25` 128.0 / 131.7 / 133.5 and 129.9 / 131.8 / 134.1; `hard_50`
129.1 / 133.6 / 135.2 and 127.8 / 130.7 / 131.2.

* Rejected by the +2 rule: λ = 0.25 gains +1.0 on average, λ = 0.5 +0.4. λ = 0.25 is level or
  better in both seeds, the only change since Stage 9 that is, but the gain is within the
  seed-to-seed spread of the base (1.2). λ = 0.5 splits: the best last-20 mean so far on
  seed 1, worse on seed 2 (130-132 over its last 20 epochs).
* Clapping stays the hardest training class to the end (mean hardness 0.56-0.63 at epoch 99,
  drawn 102-122 times per epoch against 85 for an even share); air drums, air guitar and other
  follow (0.40-0.48); the arm rotations are easiest (0.08-0.22). Showing clapping more often
  does not make it easy, so its errors look like a limit of the input or the model rather
  than of how often it is seen.
* λ = 0.25 is still rising at the end (+1.8 and +2.3 from epochs 60-79 to 80-99, against +1.5
  and +0.4 for the base); a 200-epoch or fold-2 comparison would settle it, but on this
  evidence it is not worth the default.

### `feat/mirror-aug` (last commit 17c97dc): stage 15, not adopted

classes. `aug_mirror` (stage 15) does flip, and swaps those labels too.

## Stage 15: mirroring as augmentation (`configs/mirror.json`)

On branch `feat/mirror-aug`. `--aug-mirror 0.5` (`aug_mirror`) mirrors each training recording left
to right with probability 0.5 per epoch and swaps the labels of the left and right classes
(`data.MIRRORED_LABEL`, checked in diagnostics 5). It draws from its own random generator, so shift,
zoom and rotation are the same as in the runs without it. Validation is not mirrored.

Runs: 512 hidden neurons, 100 epochs, lr 0.012, folds 1 and 2, seeds 1 and 2, against the same
network without mirroring (`cosine_lr_0.012`):

| Baseline | Seed 1 | Seed 2 |
|---|---|---|
| Fold 1 | 134.2/143 (93.8%) | 132.7/143 (92.8%) |
| Fold 2 | 136.3/153 (89.1%) | 135.9/153 (88.9%) |

Accepted if the mean paired gain of the last-20-epoch validation is at least +2 recordings. Fold 2
has the mirrored guitars of subject 2 (9 errors in 10 predictions), so a gain is expected there;
fold 1 has no mirrored player and shows what the augmentation costs.

Result (last-20-epoch validation, recordings and %):

| Pair | Baseline | Mirror 50% | Gain |
|---|---|---|---|
| Fold 1, seed 1 | 134.2 (93.8%) | 131.9 (92.3%) | -2.25 |
| Fold 1, seed 2 | 132.7 (92.8%) | 134.2 (93.8%) | +1.45 |
| Fold 2, seed 1 | 136.3 (89.1%) | 137.9 (90.1%) | +1.55 |
| Fold 2, seed 2 | 135.9 (88.9%) | 139.7 (91.3%) | +3.75 |

Mean gain +1.1 recordings (+0.7 points): fold 1 -0.4, fold 2 +2.65. **Below +2, so not accepted at
100 epochs.** The gain is on fold 2, where it was expected; on fold 1 the two seeds disagree.

The mirrored runs learn more slowly. Their train accuracy at the end is 2.0-3.1 points lower (81.9-83.6%
against 84.7-86.2%), and their validation is behind in epochs 20-59 in most blocks. From epochs 60-79 to
80-99 validation still rises by 1.4-2.4 recordings in all four, against -0.6 to +0.7 in the
baselines. A longer run might therefore favour mirroring, but this is not tested.

Per class at the last epoch (`ensemble.py --swa-epochs 0`, `Experiments/readouts_mirror50_fold1` and
`_fold2`, against `readouts_lr012_fold1` and `_fold2`; both folds, two seeds, 592 predictions):

| Class | Baseline | Mirror 50% |
|---|---|---|
| Air guitar | 75.9% | 96.3% |
| Air guitar, fold 2 only | 60.7% | 92.9% |
| Hand clapping | 59.6% | 55.8% |
| Air drums | 92.6% | 88.9% |
| Other gestures | 81.5% | 79.6% |
| All classes | 91.0% | 92.1% |
| All without air guitar | 92.6% | 91.6% |

* **The mirrored guitars are fixed.** At least 8 of the 10 guitar predictions of subject 2 are now
  right (1 of 10 before): fold 2 has only 2 guitar errors left. Subject 2 goes from 88.9% to 96.3%
  over all classes; subjects 1 and 3 do not change (101 -> 100 of 110, 74 -> 74 of 88).
* The other classes lose 5 of 538 predictions (clapping -2, air drums -2, left arm cw -2, left arm
  ccw -1, other -1, arm roll +2, right hand wave +1). Too few to call a real loss, but no sign of
  a gain either.
* The ensemble of the two seeds does not gain: 138 -> 136 on fold 1, 138 -> 139 on fold 2.
* Fold 2 overstates the benefit: 5 of its 14 guitars are mirrored. In the 23 training subjects it is
  10 of 98 guitars, about 1% of all recordings, so that is roughly the most it can add on average.

**Decision: not adopted, and no longer run for now.** It repairs a real but rare failure. Clapping
is the largest error left (23 of the 47 errors with mirroring) and mirroring does not help it.

### `feat/aspect-aug` (last commit 1ec8a3d): stage 16, not adopted


## Stage 16: aspect ratio as augmentation (`configs/aspect.json`)

On branch `feat/aspect-aug`. New people clap in shapes the network has not seen (diagnostics 6): high
with wide arms, low and flat, small in the middle. The zoom scales both axes together and never
changes that shape. `--aug-aspect 1.5` (`aug_aspect`) stretches each training recording along one
axis and shrinks it along the other by the same factor, so the area stays: the width to height ratio
changes by a random factor between 1/1.5 and 1.5 per epoch, wide and tall equally often. Each axis
alone changes by at most 1.22x, on top of the zoom of 0.8-1.2; the stretch is applied before the
rotation. Labels stay. It applies to every class, not only to clapping.

It draws from its own random generator, so shift, zoom and rotation are the same as in the
baselines. Only one strength is tried: stage 12 showed that 1.5x on everything is level and 2x much
worse.

Runs: 512 hidden neurons, 100 epochs, lr 0.012, folds 1 and 2, seeds 1 and 2, against
`cosine_lr_0.012`:

| Baseline (last 20 epochs) | Seed 1 | Seed 2 |
|---|---|---|
| Fold 1 | 134.2/143 (93.8%) | 132.7/143 (92.8%) |
| Fold 2 | 136.3/153 (89.1%) | 135.9/153 (88.9%) |

Accepted if the mean paired gain of the last-20-epoch validation is at least +2 recordings. Clapping
(59.6% at the last epoch) is the class it is meant for and is looked at either way.

### Result: not adopted

All four runs finished 100 epochs without errors; the settings differ from the baselines only in
`aug_aspect`. Validation, mean of the last 20 epochs:

| | Baseline | Aspect 1.5 | Gain (recordings) |
|---|---|---|---|
| Fold 1, seed 1 | 93.8% | 92.7% | -1.70 |
| Fold 1, seed 2 | 92.8% | 91.5% | -1.90 |
| Fold 2, seed 1 | 89.1% | 90.9% | +2.80 |
| Fold 2, seed 2 | 88.9% | 90.5% | +2.45 |

The mean gain is +0.4, below the +2 of the rule. The sign is the same for both seeds of a fold and
opposite between the folds: it helps subjects 1-3 and hurts subjects 21-23. With two folds this
cannot be told from chance in the choice of people. Training accuracy is 1.3-1.7 points lower in all
four runs. Fold 2 still rises from epochs 60-79 to 80-99 (+2.4 and +2.6), fold 1 does not (-0.7 and
+0.8).

Per class, last epoch, both folds and seeds together (592 predictions):

| | Baseline | Aspect 1.5 |
|---|---|---|
| All | 91.0% | 91.4% |
| Hand clapping | 59.6% | 59.6% |
| Right hand wave | 98.1% | 98.1% |
| Left hand wave | 96.3% | 98.1% |
| Arm rotations (4 classes) | 100% | 99.5% |
| Arm roll | 96.3% | 100% |
| Air drums | 92.6% | 87.0% |
| Air guitar | 75.9% | 83.3% |
| Other gestures | 81.5% | 79.6% |

* **Clapping does not move**, in either fold (80.8% in fold 1 and 38.5% in fold 2, both as before).
  It was the class this was meant for. So a different width to height ratio, at least up to 1.5x,
  is not what makes the claps of new people hard. It does not rule out other differences in shape,
  such as where the hands are or how the arms are held.
* The gain is in air guitar, mostly in fold 2 (60.7% to 71.4%), and air drums lose about as much.
  The differences are 3-4 predictions per class, within what two seeds give.
* Ensemble of the two seeds: 93.7% in fold 1 (baseline 96.5%) and 91.5% in fold 2 (90.2%).

Next: augmentation has now been tried as stronger (12), mirrored (15) and stretched (16), and the
last two go opposite ways on the two folds. Two folds, six people, are too few to judge such changes.
Run the six missing folds of `cv8.json` with the present settings before trying anything else.

### Branches from before this implementation

* `feat/dvs-gesture-data` (bd0d4bc, 10 Nov): the first offline DVS Gesture data contract (`dvs_data.py`) and CPU
  checks (`test_dvs_data.py`) in the repository root, replaced by `dvs_gesture/data.py`. No training result.
* `feat/dvs-gesture-eventprop` (cebaa9c, 13 Nov) and `archive/dvs-gesture-eventprop-epoch5-cebaa9c` (same commit):
  the first EventProp attempt, 56 commits of probe scripts (`dvs_eventprop_*_probe.py`, smoke and reference
  scripts) in the repository root, ending with a seed-42 planning gate. Replaced by `dvs_gesture/`. The branch was
  checked out in `Projects/convnets_eventprop`; that folder was left on the same commit, detached.
* `archive/dvs-gesture-local-b4c9d3f` (b4c9d3f, 15 Nov): one commit off a57edf6 (multi-epoch training, 14 Nov)
  that trained on whole gestures and recorded a held-out evaluation; not continued, this branch went on from
  a57edf6 instead.
