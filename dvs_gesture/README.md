# DVS Gesture with EventProp

A small conv SNN (3 conv layers, 256 or 512 LIF hidden neurons, 11 outputs) trained on DVS Gesture
with mlGeNN's EventProp compiler. Layer sizes follow the surrogate-gradient model of
Arfa et al. (2025); the training is EventProp.

Test accuracy so far (264 recordings, trained on all 23 training subjects, last epoch):

| Conv channels, hidden neurons | 16/16/8, 256 | 24/24/16, 256 | 24/24/16, 512 |
|---|---|---|---|
| One model, mean of 6 seeds | 83.9% ± 1.3 | 84.9% ± 1.2 | 87.8% ± 1.8 |
| Ensemble of the 6 seeds | 88.3% | 88.3% | 92.8% |

Everything we tried, and what came of it, is in [NOTES.md](NOTES.md).

## Setup

You need Linux, an NVIDIA GPU with 16 GB, the CUDA toolkit and Python 3.12.

```bash
git clone -b feat/dvs-gesture-mlgenn3-core https://github.com/rezaAdinepour/convnets_eventprop.git
cd convnets_eventprop/dvs_gesture
python3 -m venv .venv
source .venv/bin/activate
export CUDA_PATH=/usr/local/cuda
pip install -r requirements.txt
```

PyGeNN builds from source during the install, which is why it needs `CUDA_PATH`.

On the Sussex cluster Artemis (Slurm, A40 GPUs), [hpc/README.md](hpc/README.md) sets up the same
environment and runs every run of a config as its own GPU job.

## Data

Tonic downloads DVS Gesture from figshare, but figshare now answers scripts with a bot
check, so get the two files in a browser instead:

- https://figshare.com/ndownloader/files/38022171 (`ibmGestureTrain.tar.gz`)
- https://figshare.com/ndownloader/files/38020584 (`ibmGestureTest.tar.gz`)

and put them here:

```
dvs_gesture/data/DVSGesture/ibmGestureTrain.tar.gz
dvs_gesture/data/DVSGesture/ibmGestureTest.tar.gz
```

The first run checks their md5, unpacks them and caches the encoded recordings in `cache/`.

## Running

```bash
python run.py configs/smoke.json                      # 2 epochs, to check the setup
python run.py configs/best.json                       # 24/24/16, 100 epochs
python run.py configs/width.json --runs width_24_seed1
python run.py configs/best.json --seed 2 --lr 0.003   # any train.py option overrides the config
```

A config names a base config and lists its runs, which train one after another:

```json
{
  "base": "best.json",
  "runs": {
    "lr_3e-3": {"lr": 0.003},
    "lr_1e-2": {"lr": 0.01}
  }
}
```

`base.json` has every setting; `python train.py --help` lists them all.
Validation is subjects 21-23 of the training set. The test set is never touched during
training.

Each run gets its own folder `results/dvs_gesture_<date>_<time>_<run>/` with:

- `summary.txt`: validation accuracy (mean of the last 20 epochs and best epoch)
- `metrics.csv`, `spikes.csv`, `adjoint_limits.csv`: per-epoch logs
- `figures/`: training curves, spike rates per layer, weight change, conv1 filters,
  and the share of neurons that get no gradient because they did not spike
- `checkpoints/`: weights after every epoch
- `run_config.json`, `train.log`, the git commit

`python plots.py RUN_DIR` redraws the figures.

To keep data, cache or results somewhere else, set `DVS_GESTURE_DATA`, `DVS_GESTURE_CACHE`
and `DVS_GESTURE_RESULTS`.

## Cross-validation

`configs/cv8.json` splits the 23 training subjects into 8 validation folds (3 subjects each,
19-20 has 2) for the 24/24/16 network with 512 hidden neurons. Run the smoke config once
first, so the data is unpacked before several jobs start, then one job per fold, each with
its own cache folder (the encoding is built on the GPU in the cache folder):

```bash
python run.py configs/smoke.json
python run.py configs/cv8.json --runs cv_01-03 --cache cache/cv_01-03
python run.py configs/cv8.json --runs cv_04-06 --cache cache/cv_04-06
# ... and so on for cv_07-09, cv_10-12, cv_13-15, cv_16-18, cv_19-20, cv_21-23
```

`--seed 2` or `--epochs 400` work as for any other config. Compare configurations by the mean
over the 8 folds of each run's last-20-epoch validation accuracy (`summary.txt`).

## Test set

Only runs trained on all training subjects (`final.json`, `final_width.json`) go on the
test set:

```bash
python evaluate.py results/<run> --test
python ensemble.py results/test_ensemble results/<run 1> results/<run 2> --test --swa-epochs 0
```

## Configs

| | |
|---|---|
| `base.json` | 16/16/8, batch 32, lr 0.012 (0.006 until stage 14): every config builds on it |
| `best.json` | 24/24/16, 512 hidden neurons, batch 16, lr 0.012 with warmup and cosine, the spike regulariser on conv1-3 only above the target (`--reg-strength-conv 0 5e-9`, adopted 16 Dec 2026 over two seeds and eight folds): everything adopted so far |
| `best_before_regup.json` | 24/24/16, batch 16, the regulariser on both sides in every layer: `best.json` until 16 Dec 2026. The configs written before then build on it, so they still run what they ran |
| `final.json`, `final_width.json` | Both trained on all training subjects for 200 epochs, seeds 1-6 |
| `final_hidden.json` | `final_width.json` with 512 hidden neurons, only if `hidden_512_fold2_seed2` confirms the gain |
| `final_400.json` | The 512 network on all training subjects for 400 epochs, seeds 1-6 |
| `final_regup_400.json` | `final_400.json` with `best.json`, i.e. with the upper-limit-only conv regulariser |
| `final_regup.json` | **The final models (18 Dec 2026):** `best.json` on all 23 training subjects for 100 epochs, seeds 1-6 |
| `arfa_ours.json`, `arfa_data.json`, `arfa_neuron.json` | Branch `feat/arfa-protocol`, an analysis: the protocol of Arfa et al. (all training recordings, no augmentation, test after every epoch, best test epoch reported) with our network; with their input, network size and optimiser settings; and also with their neuron model (see NOTES) |
| `cv8_long.json` | `best.json` on the 8 folds at 400 and 200 epochs (seed 1), against `regup_cv8.json` + `regup_04-06_seed1` at 100 epochs on the same machine |
| `hidden_reg_weak.json` | `best.json` with a weaker two-sided hidden regulariser (1e-9 or 2e-10; conv stays upper-limit only), folds 4-6 and 10-12, seeds 1 and 2 |
| `hidden_reg_weak_cv8.json` | The hidden regulariser at 1e-9 (C1 winner) on the other 6 folds, seeds 1 and 2; with `hidden_reg_weak.json` all 8 folds x 2 seeds |
| `hidden_reg_ws.json` | Workstation: the hidden regulariser at 1e-9 (C1 repeated on the other machine) and 5e-10 (between the C1 values), folds 4-6 and 10-12, seeds 1 and 2 |
| `tau_syn_conv.json` | `best.json` with a longer synaptic time constant into conv1-3 only (`--tau-syn-conv-ms` 10 or 20 ms; hidden and output keep 5 ms), folds 4-6 and 10-12, seeds 1 and 2 |
| `grad_limit.json` | `best.json` with the adjoint clamp loosened (`grad_limit` 1000) or practically off (1e5) instead of 200, folds 4-6 and 10-12, seeds 1 and 2 |
| `seeds.json`, `folds.json` | More seeds; validation on subjects 1-3 instead |
| `regulariser.json`, `reg_target.json` | Spike regulariser off, weaker, or other targets |
| `tau.json` | Per-neuron, learned tau_mem in the hidden layer |
| `temporal.json` | Random 4 s windows, time stretch |
| `width.json` | 24/24/16 and 32/32/16 |
| `adapt.json`, `delays.json` | Adaptive threshold; learned delays (not run) |
| `conv_activity.json` | Higher spike target for the conv layers only |
| `high_rate.json` | Very high spike rates in every layer |
| `clip.json` | `best_before_regup.json` without adjoint clipping |
| `freeze.json` | `best_before_regup.json` with the conv weights frozen at their start values |
| `hidden.json` | `best_before_regup.json` with 512 hidden neurons instead of 256 |
| `readout_window.json` | `best_before_regup.json` with 512 hidden neurons, the readout only from 1 or 2 s to the end of the trial (`--readout-start-ms`) |
| `aug_anneal.json` | `best_before_regup.json` with 512 hidden neurons, augmentation fading out over the last 20 or 40 epochs (`--aug-anneal-epochs`) |
| `aug_strong.json` | `best_before_regup.json` with 512 hidden neurons, 1.5x and 2x stronger shift, zoom and rotation |
| `lr_schedule.json` | `best_before_regup.json` with 512 hidden neurons, the lr halved whenever validation or the training loss stops improving (`--lr-schedule plateau`), or cosine from 0.012 (also on fold 2) |
| `cv8.json` | `best_before_regup.json` with 512 hidden neurons on each of 8 validation folds (see Cross-validation) |
| `conv_lr.json` | `best_before_regup.json` with another learning rate (x0.1 to x3) for the conv weights only |
| `arfa_conv.json` | Diagnostic: conv layers started from the surrogate-gradient kernels of Arfa et al. (`--arfa-scale`), frozen or trained |
| `layers.json` | Diagnostic: conv layers fixed at the weights of a surrogate-gradient run (`--init-run`), hidden and output trained by EventProp |
| `conv_from_sg.json` | Diagnostic: conv layers started from the same surrogate-gradient weights and trained by EventProp, with and without the spike regulariser on them (`--reg-strength-conv`) |
| `conv_reg_upper.json` | The spike regulariser on conv1-3 only limits rates above the target (`--reg-strength-conv 0 5e-9`), from surrogate-gradient and from random weights |
| `regup_cv8.json` | The upper-limit-only conv regulariser on the seven other folds of `cv8.json` |
| `hidden_reg_upper.json` | `regup` plus the hidden regulariser only above the target (100 or 400), subjects 4-6 |
| `regup_cv8_seed2.json`, `cv8_seed2.json` | `regup` and its reference with seed 2 (the reference only where it is missing) |
| `blend.json` | `best_before_regup.json` with half of each epoch's recordings blended with another of the same class |

## Files

| | |
|---|---|
| `run.py` | Runs a config, then plots each run |
| `train.py` | Trains one run |
| `model.py` | Network and compilers |
| `data.py` | Dataset, encoding, cache, augmentation |
| `plots.py` | Figures and summary |
| `evaluate.py`, `ensemble.py` | Accuracy of one run or an ensemble |
| `surrogate.py` | Control: the network of an EventProp run trained with surrogate gradients (PyTorch, own environment) |
| `conv1_similarity.py` | Our conv1 filters against those of Arfa et al. |
| `gradient_check.py` | EventProp gradients against finite differences, with and without adjoint clipping |
| `input_stats.py` | Diagnostic: the encoded input of a few classes (spike rate, ON/OFF, where, rhythm) |
| `margins.py` | Diagnostic: how sure the network is, from the readouts saved by `ensemble.py` |
| `rasters.py` | Diagnostic: spikes of every layer (also with the rows sorted by spike count) and output traces of the recordings picked by `margins.py` |
| `reference_rates.py` | Diagnostic: the same figures and per-layer spike rates for the surrogate-gradient network of Arfa et al. (PTQ and QAT checkpoints), next to ours (PyTorch, own environment) |
| `our_rates.py` | Diagnostic: our counterpart of `reference_rates.py`, per-neuron spike rates and the readout of a run on its validation recordings |
| `selectivity.py` | Diagnostic: silence, sparseness and gesture selectivity of neurons and conv channels per layer, ours next to the reference, from the per-recording counts of `our_rates.py` and `reference_rates.py` |
| `sg_gradient_check.py` | Diagnostic: the surrogate gradient on the weights and recordings of a `gradient_check.py` folder, against the same kind of finite differences, and its cosine with the EventProp gradient (PyTorch, own environment) |
| `guitar_hands.py` | Diagnostic: which side the other hand is on in the air guitar recordings, per subject |
| `mirror_test.py` | Diagnostic: a trained network on mirrored input (`ensemble.py --mirror`) |
| `clapping.py` | Diagnostic: which hand clapping recordings are missed, how they differ, and whether a simple classifier finds them |
| `timing_test.py` | Diagnostic: a trained network on input with blurred or shuffled spike times: does it use the rhythm? |
| `rhythm_mix.py` | Diagnostic: would the network gain from a rhythm classifier next to it? |
| `cv_summary.py` | Cross-validation per fold, class, subject and lighting, from the readouts saved by `ensemble.py` |
| `third_party/` | EvDownsampling (MIT) and the Arfa et al. checkpoint (Apache 2.0), also used by `arfa_conv.json` |
