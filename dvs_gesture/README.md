# DVS Gesture ConvSNN trained with EventProp

A small convolutional spiking network (3 conv layers, 256 LIF hidden neurons, 11 outputs)
trained on DVS Gesture with mlGeNN's EventProp compiler. The layer sizes follow the
surrogate-gradient model of Arfa et al. (2025); the training here is EventProp.

Test accuracy (264 recordings, trained on all 23 training subjects, last epoch):

| Conv channels | 16/16/8 (`final.json`) | 24/24/16 (`final_width.json`) |
|---|---|---|
| Single model, 6 seeds | 83.9% ± 1.3 | 84.9% ± 1.2 |
| Ensemble of the 6 seeds (mean softmax) | 88.3% | 88.3% |

The full history of experiments is in [NOTES.md](NOTES.md).

## Setup

Needs Linux, an NVIDIA GPU with 16 GB (the EventProp spike buffers alone take about 8 GB),
the CUDA toolkit (`nvcc`) and Python 3.12.

```bash
git clone -b feat/dvs-gesture-mlgenn3-core https://github.com/rezaAdinepour/convnets_eventprop.git
cd convnets_eventprop/dvs_gesture
python3 -m venv .venv
source .venv/bin/activate
export CUDA_PATH=/usr/local/cuda    # your CUDA folder
pip install -r requirements.txt
```

PyGeNN is built from source during `pip install`, which needs `CUDA_PATH`.

## Run

```bash
python run.py configs/smoke.json                              # 2 epochs, checks the setup
python run.py configs/base.json                               # best settings, 100 epochs
python run.py configs/regulariser.json                        # all runs of a sweep
python run.py configs/regulariser.json --runs reg_off_seed1   # some of them
python run.py configs/base.json --seed 2 --epochs 50          # override any setting
```

The first run downloads DVS Gesture (3.1 GB, 18 GB unpacked) into `data/` and caches the
encoded recordings in `cache/`. 100 epochs take about 1.5 hours on an RTX 4080.

Each run gets its own folder, `results/dvs_gesture_<date>_<time>_<run>/`:

| | |
|---|---|
| `summary.txt` | Validation accuracy (mean of the last 20 epochs, best epoch) and train accuracy |
| `figures/training_curves.png` | Train and validation accuracy, train loss |
| `figures/activity.png` | Spike rate per layer over training: mean, ± 1 sd and 5th–95th percentile across neurons, regulariser target |
| `figures/weight_change.png` | How far each layer's weights move from their initial values |
| `figures/conv1_filters.png` | Our conv1 filters matched one-to-one to those of Arfa et al., with their cosine similarity |
| `figures/tau.png` | Only with `tau_layers`: tau_mem across neurons over training, initial and final histograms |
| `figures/silent_gradients.png` | Share of (neuron, example) pairs per layer that get no EventProp gradient (the neuron did not spike) |
| `run_config.json` | Every setting of the run |
| `metrics.csv`, `spikes.csv`, `adjoint_limits.csv` | Per-epoch logs |
| `checkpoints/` | Weights before training and after every epoch |
| `train.log` | Console output |

`python plots.py RUN_DIR` redraws the figures of a run.

## Configs

`configs/base.json` holds every shared setting (the best configuration so far). Each other
config starts from it with `"base": "base.json"` and changes only what it tests; its `runs`
are trained one after another.

| Config | |
|---|---|
| `base.json` | Best settings: validation subjects 21-23, 100 epochs, seed 1 |
| `smoke.json` | The same for 2 epochs |
| `seeds.json` | Seeds 1-3 |
| `final.json` | Trained on all training subjects for 200 epochs, seeds 1-6 (the models we test) |
| `folds.json` | Validation subjects 1-3 instead of 21-23 |
| `regulariser.json` | Spike-count regulariser off or 10x weaker |
| `reg_target.json` | Regulariser target 200 or 400 spikes per trial |
| `tau.json` | Own tau_mem per neuron in the hidden layer: heterogeneous fixed, heterogeneous learned, or learned from 50 ms (batch 16) |
| `temporal.json` | Random 4 s windows of the whole recording, optionally time-stretched 0.8-1.25x |
| `width.json` | Wider conv layers, 24/24/16 or 32/32/16 channels (batch 16) |
| `adapt.json` | Adaptive threshold in the hidden layer, tau_adapt 500 or 2000 ms |
| `delays.json` | Learned delays on the hidden -> output connection |
| `conv_activity.json` | Higher spike target for conv1-conv3 only (24/24/16), so more conv neurons get a gradient |
| `high_rate.json` | All spiking layers at 1000 or 2000 spikes per neuron per trial (250-500 Hz), optionally with doubled initial weights |

A new experiment is a new file, for example `configs/my_test.json`:

```json
{
  "base": "base.json",
  "runs": {
    "lr_3e-3": {"lr": 0.003},
    "lr_1e-2": {"lr": 0.01}
  }
}
```

Any option of `python train.py --help` can be a config key (with `_` instead of `-`).

## Test set

Only runs trained on all training subjects (`final.json`) can be evaluated on the test set:

```bash
python evaluate.py results/<final run> --test
python ensemble.py results/test_ensemble results/<final run 1> results/<final run 2> --test --swa-epochs 0
python evaluate.py results/<run> --windows 3 --stride-ms 1000      # mean softmax over 3 windows per recording
```

## Other locations

Data, cache and results go to `data/`, `cache/` and `results/` next to this file. To keep
them elsewhere, set `DVS_GESTURE_DATA` (the folder that holds `DVSGesture/`),
`DVS_GESTURE_CACHE` and `DVS_GESTURE_RESULTS`, or pass `--data`, `--cache` and `--results`
to `run.py`.

## Files

| | |
|---|---|
| `run.py` | Trains the runs of a config, then plots them |
| `train.py` | Training of one run (called by `run.py`) |
| `model.py` | Network and compilers |
| `data.py` | Dataset, encoding (EvDownsampling), cache, augmentation |
| `plots.py` | Figures and summary of a run |
| `evaluate.py` | Validation or test accuracy of one run |
| `ensemble.py` | Accuracy of several runs and their ensemble |
| `conv1_similarity.py` | Conv1 filters of several runs against Arfa et al., each other and chance |
| `third_party/` | EvDownsampling (MIT) and the Arfa et al. checkpoint (Apache 2.0) |
