# Parallel CSWin+KAN Transformer for Brain Tumor MRI Classification

PyTorch implementation of a hybrid transformer for **ten-class brain tumor MRI classification**
(nine tumor types and a normal class). In every block, a shared layer normalization feeds two
branches that run **in parallel**: cross-shaped window attention (CSWin) and a feed-forward module
with group-wise rational (KAN-inspired) activations. Each branch is scaled by its own LayerScale
vector before the two outputs are added to the residual stream. The model is trained from scratch
at 512 x 512 resolution.

Test accuracy on the independent test set (1,000 images, 100 per class): **98.90 %**
(Cohen's kappa = MCC = 0.988).

## Repository structure

| File | Purpose |
|---|---|
| `parallel_cswin_kan_classes.py` | model definition (`ParallelCSWinKANTransformer`) |
| `cswin_official.py` | attention and merge layers from the official CSWin-Transformer repository (MIT License, Microsoft) |
| `train_parallel_kan.py` | training with early stopping, checkpoints and a per-epoch log |
| `evaluate_test.py` | test-set evaluation: accuracy, per-class metrics, confusion matrix |
| `gradcam_test.py` | Grad-CAM visualisation of the trained model |
| `count_params.py`, `count_all_params.py` | parameter counts of the proposed model and of the baselines |

## Setup

```bash
conda create -n cswinkan python=3.10 -y
conda activate cswinkan
pip install -r requirements.txt
```

## Data

The scripts expect an `ImageFolder`-style dataset (one sub-folder per class):

```
dataset/
  train/<class_name>/*.png
  val/<class_name>/*.png
  test/<class_name>/*.png
```

with the classes `astrocytoma, ependymoma, germinoma, glioblastoma, medulloblastoma, meningioma,
no_tumor, oligodendroglioma, pituitary, schwannoma`. The images come from public Kaggle brain-MRI
collections and are not included here; see the paper for the sources and the split procedure.
Point the scripts to your copy with:

```bash
export DATA_DIR=/path/to/dataset
```

## Training

```bash
python3 train_parallel_kan.py
```

Main settings: 512 x 512 input, AdamW (lr 5e-4, weight decay 0.05), micro-batch 8 with 8 gradient
accumulation steps (effective batch 64), 5 warm-up epochs followed by a cosine schedule, label
smoothing 0.1, stochastic depth 0.1, mixed precision, early stopping with patience 5.
Checkpoints are written to `./checkpoints_parallel_kan/`; training resumes automatically from
`checkpoint_latest.pth`.

## Evaluation

```bash
python3 evaluate_test.py
```

Writes `results/test_report.txt`, `results/test_report.json` and `results/confusion_matrix.png`.

## Grad-CAM

```bash
python3 gradcam_test.py --list-layers      # layer names
python3 gradcam_test.py                    # candidate images (10 correctly classified per class)
python3 gradcam_test.py --compose 3,1,7,2,5,4,9,6,8,10   # build a figure from chosen candidates
```

The default target layer is the last block of stage 4 (`stage4.1`); `--layer stage3.5` gives
higher-resolution maps. See the header of `gradcam_test.py` for all options.

## Note on the KAN-inspired module

`GRKANMlp` is a simplified feed-forward module inspired by the group-rational KAN (GR-KAN) of
Yang and Wang, *Kolmogorov-Arnold Transformer*. It places one group-wise rational activation
(cubic numerator, quadratic denominator, 4 groups) between two linear layers. It is not a full
reproduction of the GR-KAN layer of that paper.

## Acknowledgements

`cswin_official.py` is taken from [CSWin-Transformer](https://github.com/microsoft/CSWin-Transformer)
(Copyright (c) Microsoft Corporation, MIT License).

## License

MIT, see `LICENSE`. The licence of `cswin_official.py` is stated in its header.
