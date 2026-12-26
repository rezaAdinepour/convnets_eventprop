# convnets_eventprop

Convolutional spiking neural networks trained with EventProp in mlGeNN.

- [Mirror test-time augmentation on DVS Gesture](dvs_gesture/mirror_tta/README.md)
  reached **1,024/1,077 (95.0789%)** in pooled, subject-separated validation.
  This is an ensemble result on the official training split. The official test
  split was excluded from this experiment.
- [dvs_gesture/](dvs_gesture/README.md): a conv SNN on DVS Gesture, trained with EventProp, and its
  comparison with the surrogate-gradient network of Arfa et al. (2025).
- The scripts in this folder are the original EventProp conv net experiments on MNIST, Omniglot
  and mini-ImageNet.
