# DVS Gesture with EventProp

The [mirror TTA workflow](mirror_tta/README.md) covers temporal features,
EventProp training, the eight-fold validation ensemble and the Artemis jobs.
It reached **95.0789% pooled validation accuracy**. The architecture and test
results below describe the earlier spatial baseline.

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
git clone --single-branch -b feat/dvs-gesture-eventprop-mirror-tta https://github.com/rezaAdinepour/convnets_eventprop.git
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

## Synchronous EventProp experiment

The historical results above use the original loop. The new experiment is opt-in.
The [Artemis guide](slurm/README.md#validation-experiment-from-a-workstation-snapshot) describes
the workstation command. All four conditions in [replay.json](configs/replay.json) use
`best.json`, seed 1 and the same two validation splits. Each subject belongs to one split
within a run. The unit of accuracy is one recording, including for the windowed loss.

| Condition | Training procedure |
|---|---|
| `stock` | Original mlGeNN pipelined loop |
| `sync` | One forward pass followed by replay at the same weights and one Adam step |
| `local` | `sync` plus 0.25 times the mean cross-entropy over eight temporal windows |
| `deep` | `local` plus 0.5 times the mean cross-entropy of two auxiliary classifiers on conv2 and conv3 |

In the first successful two-epoch run, the five shared initial weight files had a
different combined hash in `deep` despite identical seeds. For the long comparison,
[`replay_initial.py`](replay_initial.py) reads the five `initial-*-weight.npy` files
from a stock run after checking both stock folds agree. These are saved before epoch
zero. Each job copies them to the GPU, saves them back and checks the full SHA-256
before training. Auxiliary weights must start at zero. Adam starts fresh and the
shuffle seed is reset after initialisation. Keep the original snapshot for provenance.
The `sync` versus `stock` comparison changes replay timing, update count, Adam step
indexing and the handling of partial batches together. It cannot isolate any one of them.

In mlGeNN at `a00d91b`, `CompiledTrainingNetwork._train_validate` stops at the last forward batch.
`EventPropCompiler.create_compiled_network` runs GradientLearn only on batches after batch zero,
using the previous batch's tape. This leaves one batch without an update each epoch, and an
intervening update can change weights between a forward pass and its replay. Adam's step also
counts the warm-up presentation. The size of the effect on accuracy is unknown.

[same_batch.py](same_batch.py) uses the compiler's generated adjoints, reductions and Adam updates.
It sets Trial to zero for validation. With B=16, the 923 and 934 training recordings get 58 and
59 updates respectively. Spare lanes are distributed across batches. They have zero input and
classification drive and add zero spike deviation. Each real example has the same 1/B scale.
The extra silent pass costs simulation time. The training code reads the regulariser's spike
counts directly to avoid transferring the spike raster.

The saved CUDA in the 14 Dec `regup_04-06_seed1` run shows why shorter windows could help.
In `dvs_gesture_trainEventPropCompiler_CODE/synapseUpdate.cc` lines 128–129, a hidden spike
gets feedback proportional to `weight * (Lambdav / 20 - LambdainSyn / 5)`.
At a steady drive, `neuronUpdate.cc` lines 256–259 give `LambdainSyn = Lambdav * 5/20`,
so these contributions cancel. The 3999 ms kernel changes slowly compared with 5 and 20 ms.
How much this matters in the trained network is an open question.

The temporal term gives the same classifier feedback over intervals of about 500 ms, preserving
continuous state. Each interval uses its own exponentially weighted average voltage and is weighted
by its share of observed duration. The auxiliary classifiers provide shorter feedback paths.
All learning uses EventProp from scratch. Inference always uses the original 11-class readout.
The loss weights are hypotheses. Two-epoch validation gains do not establish a durable improvement.

For `sync`, `local` and `deep`, `metrics.csv` reports the online whole-gesture CE in `train_loss`,
fresh validation CE, the two additional CE terms before weighting, their combined classification
`objective` including gesture CE, and update counts. The spike regulariser acts separately.
`gradients.csv` records the mean batch gradient RMS and weight change per layer each epoch.
The stock loss is mlGeNN's delayed measurement and omits the last batch. Compare validation
accuracy and the fresh reloads across conditions. The existing `gradient_check.py` measures
only whole-gesture CE on the inference network, excluding training-only losses.

For the linear readouts only, `gradients.csv` also compares two ways of computing the derivative
with respect to scaling each class's incoming weights. The forward estimate sums
`(probability - one_hot) * logit / batch_size`, including each weighted CE term. The replay
estimate sums `weight * reduced_gradient` over incoming weights before Adam. The cosine and
ratio of norms pool these class derivatives over an epoch. Expect a positive cosine near one
for aligned gradients. The ratio can differ from one because EventProp discretises continuous
dynamics. A negative cosine or a zero slope merits investigation even after a successful reload.
This check cannot validate the gradients of earlier spiking layers.

`run.py --verify-validation` loads the **last** checkpoint through `ensemble.py` in a fresh
process and compares every predicted class against `validation_last.npz`. It writes
`reload.json`, including the maximum logit discrepancy. A disagreement needs inspection.
Two epochs check execution and reloads. For the 100-epoch comparison, use mean validation
accuracy over epochs 80–99 and report each fold separately. Confirm promising effects over all
eight folds with multiple seeds before selecting a model. The official test recordings are
excluded from this experiment.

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
