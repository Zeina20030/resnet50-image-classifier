# ResNet-50 Image Classifier (12-Class, CPU-Trained)

Transfer learning image classifier built on an ImageNet-pretrained **ResNet-50**,
fine-tuned to recognize a hand-picked **12-class subset of the Oxford-IIIT Pet
Dataset**. The whole thing is designed to train in well under an hour on a
regular CPU — no GPU required.

## Results

| Metric | Value |
|---|---|
| Test accuracy | **96.7%** |
| Best validation accuracy | 99.4% |
| Test set size | 1,199 images |
| Classes | 12 |
| Training time (CPU, 12 cores) | ~33 min (8 head epochs + 5 fine-tune epochs) |

Per-class test performance ranges from 89% F1 (Chihuahua, the hardest class —
mostly confused with the visually similar Sphynx cat and Shiba Inu at small
scale) up to 100% F1 (Great Pyrenees, Yorkshire Terrier). Full breakdown in
[`outputs/metrics.json`](outputs/metrics.json).

See [`outputs/metrics.json`](outputs/metrics.json) for full per-class precision/recall/F1,
[`outputs/confusion_matrix.png`](outputs/confusion_matrix.png) for the confusion matrix, and
[`outputs/training_curves.png`](outputs/training_curves.png) for the training/validation curves.

![Confusion matrix](outputs/confusion_matrix.png)
![Training curves](outputs/training_curves.png)

## Why this dataset

The brief was: high accuracy (~94%), 12 classes, standard dataset, trainable
on CPU in reasonable time. That ruled out full ImageNet-scale training and any
setup that requires backpropagating through a full ResNet-50 on tens of
thousands of images.

[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) is a good fit:

- It's a standard, well-known benchmark dataset (37 cat/dog breeds, ~7,400 images).
- Each class has ~200 images total, so a 12-class subset is small enough
  (~2,400 images) to train quickly on CPU.
- Real, moderately-sized photographs (not tiny 32x32 thumbnails), so
  ImageNet-pretrained convolutional features transfer well.

**Class selection.** Rather than a random 12-class subset (which could include
visually near-identical breeds like several look-alike short-hair cats), the
12 classes were hand-picked to be visually distinct — different silhouettes,
coat textures, colors, and sizes — so the classification problem is genuinely
learnable from transfer-learned features instead of hinging on fine-grained
texture cues a CPU-budget model would struggle with:

`Sphynx, Bengal, Russian Blue, Persian, Chihuahua, Pug, Great Pyrenees, Beagle,
Shiba Inu, Saint Bernard, Yorkshire Terrier, Boxer`

## Approach: transfer learning, tuned for CPU budgets

Full fine-tuning of all ~23M ResNet-50 parameters on CPU is slow because every
epoch backpropagates through the entire network. Instead, training happens in
two cheap phases:

**Phase 1 — train a new classification head, backbone frozen.**
Every ResNet-50 convolutional layer is frozen (`requires_grad=False`). Only a
new `Dropout -> Linear(2048, 12)` head is trained. Backprop stops at the head,
so each epoch is dominated by cheap forward passes only — this is the phase
that makes CPU training practical, and it's also where most of the accuracy
comes from, since ImageNet-pretrained ResNet-50 features already encode
strong general-purpose visual representations (including from ImageNet's own
dog-breed classes).

**Phase 2 — light fine-tuning of `layer4`.**
The final residual block (`layer4`, ~15M params) is unfrozen and trained at a
low learning rate for a few epochs, while `layer1`-`layer3` stay frozen. This
lets the network adapt its highest-level features to the target breeds
without the cost (or overfitting risk) of fine-tuning the whole backbone.

Data augmentation (random resized crop, horizontal flip, mild color jitter)
is applied during training to help generalization on a fairly small dataset.

## Project structure

```
src/
  config.py     # class list, image size, normalization constants
  data.py       # dataset download, 12-class filtering, stratified split, dataloaders
  model.py      # ResNet-50 construction, freeze/unfreeze helpers
  train.py      # two-phase training loop, checkpointing, history logging
  evaluate.py   # test-set evaluation, confusion matrix, metrics report
outputs/        # metrics.json, confusion_matrix.png, training_curves.png, history.json
```

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python -m src.train
```

This downloads Oxford-IIIT Pet automatically into `data/` on first run
(~800MB), trains both phases, and saves the best checkpoint (by validation
accuracy) to `outputs/best_model.pt` plus a training history to
`outputs/history.json`.

Key options (see `python -m src.train --help`):

| Flag | Default | Meaning |
|---|---|---|
| `--epochs-head` | 8 | Epochs training the frozen-backbone classification head |
| `--epochs-finetune` | 5 | Epochs fine-tuning `layer4` |
| `--lr-head` | 1e-3 | Learning rate for phase 1 |
| `--lr-finetune` | 1e-4 | Learning rate for phase 2 |
| `--batch-size` | 32 | Batch size |
| `--threads` | all cores | CPU threads used by PyTorch |

## Evaluate

```bash
python -m src.evaluate
```

Loads `outputs/best_model.pt`, runs inference on the held-out test split, and
writes `outputs/metrics.json`, `outputs/confusion_matrix.png`, and
`outputs/training_curves.png`.

## Notes / limitations

- The trained checkpoint (`outputs/best_model.pt`, ~90MB) is not committed to
  this repo (see `.gitignore`) to keep it lightweight — run `python -m src.train`
  to reproduce it.
- Train/val/test splits are stratified by class: the official Oxford-IIIT Pet
  `test` split is held out entirely for the final test accuracy figure; the
  official `trainval` split is further divided into train/val internally.
