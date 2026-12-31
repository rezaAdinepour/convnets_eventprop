# convnets_eventprop

Convolutional spiking neural networks trained with EventProp in mlGeNN.

## DVS Gesture with EventProp

The selected six-model convolutional spiking neural network ensemble
uses EventProp learning in GeNN and mlGeNN.

| Evaluation | Correct | Accuracy |
|---|---:|---:|
| Eight-fold subject-separated validation | 1,045 / 1,077 | 97.0288% |
| **Official DVS Gesture test** | **250 / 264** | **94.6970%** |

The final ensemble combines a direct event-stream network, a spatial
co-activity network and a temporal motion network. Each architecture
uses two independently trained seeds.

[Full results, architecture and reproduction instructions](DVS_GESTURE_RESULTS.md)

[EventProp implementation](dvs_gesture/final_eventprop/)

## Earlier experiments

- [Mirror test-time augmentation on DVS Gesture](dvs_gesture/mirror_tta/README.md)
  reached **1,024/1,077 (95.0789%)** in pooled, subject-separated validation.
  This is an ensemble result on the official training split. The official test
  split was excluded from this experiment.
- [dvs_gesture/](dvs_gesture/README.md): a conv SNN on DVS Gesture, trained with EventProp, and its
  comparison with the surrogate-gradient network of Arfa et al. (2025).
- The scripts in this folder are the original EventProp conv net experiments on MNIST, Omniglot
  and mini-ImageNet.
