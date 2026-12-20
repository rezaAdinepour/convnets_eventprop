# DVS Gesture with EventProp

A convolutional spiking neural network trained on the DVS Gesture dataset with exact gradients
(EventProp) in [mlGeNN](https://github.com/genn-team/ml_genn). The layer layout follows the
surrogate-gradient network of Arfa et al. (2025), made wider.

| Layer | Size |
|---|---|
| Input | 34x34x2 (32x32 EvDownsampling of the 128x128 sensor, 1 px silent border), first 4 s |
| Conv1 | 5x5, stride 2, 24 channels |
| Conv2 | 3x3, 24 channels |
| Conv3 | 2x2 sum pool, 3x3, 16 channels |
| Hidden | 2x2 sum pool, 512 LIF neurons |
| Output | 11 leaky integrators; softmax of their exponentially weighted mean voltage |

LIF neurons with tau_mem 50 ms and exponential synapses (5 ms), 1 ms time steps. Adam
(lr 0.012, 5 warm-up epochs, then cosine) for 100 epochs, batch 16, cross-entropy loss, random
shift, zoom and rotation of the input, and a spike-count regulariser (on conv1-3 it only acts
above the target rate).

## Results

Test set (264 recordings), networks trained on all 23 training subjects (`configs/final.json`),
weights after the last epoch:

| | Test accuracy |
|---|---|
| One network, mean ± sd of 6 seeds | 87.7% ± 2.1 |
| Ensemble of the 6 seeds | 90.9% |

Arfa et al. report 95.07% for their surrogate-gradient network, with the epoch chosen on the test
set. Trained under their protocol (all training recordings, no augmentation, test after every
epoch, best epoch reported), EventProp gives (mean of 3 seeds):

| Config | Last epoch | Best epoch on the test set |
|---|---|---|
| `arfa_ours.json`: our network and settings | 84.2% | 87.4% |
| `arfa_data.json`: their input (whole recordings), network size and optimiser | 72.0% | 73.7% |
| `arfa_neuron.json`: also their neuron model (delta synapses, subtract reset, tau 13.78 ms) | 49.9% | 60.6% |

The same network trained with surrogate gradients (`surrogate.py`, same data, start weights and
schedule) reaches 4.6 to 13.2 points higher validation accuracy than with EventProp.

## Setup

Linux, an NVIDIA GPU with 16 GB, the CUDA toolkit and Python 3.12:

```bash
git clone -b feat/dvs-gesture-mlgenn3-core https://github.com/rezaAdinepour/convnets_eventprop.git
cd convnets_eventprop/dvs_gesture
python3 -m venv .venv
source .venv/bin/activate
export CUDA_PATH=/usr/local/cuda
pip install -r requirements.txt
```

PyGeNN is built from source during the install, which is why it needs `CUDA_PATH`.
`surrogate.py`, `sg_gradient_check.py` and `reference_rates.py` use PyTorch instead of mlGeNN;
install `requirements-torch.txt` in a second environment for them.

## Data

Tonic downloads DVS Gesture from figshare, but figshare answers scripts with a bot check, so
download the two files in a browser:

- https://figshare.com/ndownloader/files/38022171 (`ibmGestureTrain.tar.gz`)
- https://figshare.com/ndownloader/files/38020584 (`ibmGestureTest.tar.gz`)

and put them in `dvs_gesture/data/DVSGesture/`. The first run unpacks them and caches the encoded
recordings in `cache/`. `DVS_GESTURE_DATA`, `DVS_GESTURE_CACHE` and `DVS_GESTURE_RESULTS` move
data, cache and results elsewhere.

## Training

```bash
python run.py configs/smoke.json                     # 2 epochs, to check the setup
python run.py configs/best.json                      # validation on subjects 21-23
python run.py configs/cv8.json --runs cv_04-06       # one of 8 cross-validation folds
python run.py configs/final.json                     # all training subjects, seeds 1-6
python run.py configs/best.json --seed 2 --lr 0.006  # any train.py option overrides the config
```

A config names a base config and may list runs, which are trained one after another.
`python train.py --help` lists every setting. Each run gets a folder
`results/dvs_gesture_<date>_<time>_<run>/` with `metrics.csv` (accuracy and loss per epoch),
`spikes.csv` (spike rates per layer and epoch), `summary.txt`, `figures/`, the weights after
every epoch in `checkpoints/`, `run_config.json` and `train.log`.

## Test set

Only runs trained on all training subjects go on the test set:

```bash
python ensemble.py results/test_final results/dvs_gesture_*_final_seed* --test
```

## Analysis

| Script | |
|---|---|
| `surrogate.py` | The network of an EventProp run trained with surrogate gradients instead (PyTorch) |
| `gradient_check.py` | EventProp gradients of a trained run against finite differences |
| `sg_gradient_check.py` | The surrogate gradient on the same weights and recordings, and its cosine with EventProp's |
| `our_rates.py` | Spike rate of every neuron of a run on its validation recordings |
| `reference_rates.py` | The same for the trained network of Arfa et al. (PyTorch) |
| `selectivity.py` | Silence, sparseness and gesture selectivity per layer, ours next to theirs |
| `plots.py` | Summary and figures of a run (`run.py` calls it after training) |

To test whether the gap to surrogate gradients lies in the conv layers, train hidden and output
by EventProp on top of the conv layers of a surrogate-gradient run:

```bash
python run.py configs/cv8.json --runs cv_04-06 --init-run <surrogate run> --freeze conv1 conv2 conv3
```

## Files

| | |
|---|---|
| `run.py` | Trains the runs of a config and plots them |
| `train.py` | Trains one run |
| `model.py` | Network and mlGeNN compilers |
| `data.py` | Dataset, encoding, cache and augmentation |
| `ensemble.py` | Accuracy of runs and of their ensemble |
| `configs/` | `base.json` (the 16/16/8 layout of Arfa et al.), `best.json`, `final.json`, `cv8.json`, `smoke.json`, `arfa_*.json` |
| `third_party/` | EvDownsampling (MIT) and the checkpoint of Arfa et al. (Apache 2.0) |

## References

- Arfa et al. (2025): surrogate-gradient DVS Gesture network deployed on SpiNNaker2; code in
  their repository "deep-snn-deployment-on-spinnaker2-single-chip-using-nir".
- Wunderlich and Pehle (2021), Event-based backpropagation can compute exact gradients for
  spiking neural networks. Scientific Reports 11, 12829.
- Nowotny, Turner and Knight (2025), Loss shaping enhances exact gradient learning with
  EventProp in spiking neural networks. Neuromorphic Computing and Engineering.
