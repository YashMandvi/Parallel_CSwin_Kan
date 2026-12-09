"""
Evaluates the trained ParallelCSWinKANTransformer on the held-out test split
(<DATA_DIR>/test).

Produces:
  - Overall accuracy
  - Per-class precision, recall, F1-score, support
  - Macro and weighted averages
  - Confusion matrix (printed + saved as a PNG heatmap)
  - Everything also saved to results/test_report.txt and results/test_report.json

Run:
  python3 evaluate_test.py
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support,
)
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display needed, just save to file
import matplotlib.pyplot as plt

from parallel_cswin_kan_classes import ParallelCSWinKANTransformer

# ---------------- Config ----------------
DATA_DIR = os.environ.get("DATA_DIR", "./dataset")   # export DATA_DIR=/path/to/dataset
CHECKPOINT_PATH = "./checkpoints_parallel_kan/best_kan.pth"
RESULTS_DIR = "./results"
NUM_CLASSES = 10
IMG_SIZE = 512
BATCH_SIZE = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------- Data ----------------
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

test_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

test_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "test"), transform=test_tf)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)

class_names = test_ds.classes
print(f"Test set: {len(test_ds)} images across {len(class_names)} classes")
print("Classes:", class_names)
assert len(class_names) == NUM_CLASSES, \
    f"Expected {NUM_CLASSES} classes, found {len(class_names)}: {class_names}"

# ---------------- Model ----------------
print(f"\nLoading model from {CHECKPOINT_PATH} ...")
model = ParallelCSWinKANTransformer(
    img_size=IMG_SIZE, in_chans=3, num_classes=NUM_CLASSES,
    embed_dim=64, depth=[2, 2, 6, 2], split_size=[1, 2, 8, 8],
    num_heads=[2, 4, 8, 16], kan_groups=4,
)

ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
# supports both a plain state_dict OR a full training-state dict (with "model_state" key)
state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()
print("Model loaded successfully.\n")

# ---------------- Run inference on the whole test set ----------------
all_preds, all_labels = [], []

with torch.no_grad():
    for i, (imgs, labels) in enumerate(test_loader):
        imgs = imgs.to(DEVICE)
        outputs = model(imgs)
        _, preds = outputs.max(1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.numpy().tolist())
        if (i + 1) % 20 == 0:
            print(f"  processed {i+1}/{len(test_loader)} batches...", flush=True)

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

# ---------------- Metrics ----------------
overall_acc = accuracy_score(all_labels, all_preds)
precision, recall, f1, support = precision_recall_fscore_support(
    all_labels, all_preds, labels=list(range(NUM_CLASSES)), zero_division=0
)
report_dict = classification_report(
    all_labels, all_preds, target_names=class_names,
    output_dict=True, zero_division=0
)
report_text = classification_report(
    all_labels, all_preds, target_names=class_names, zero_division=0
)
cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))

# ---------------- Print summary ----------------
print("\n" + "=" * 70)
print(f"OVERALL TEST ACCURACY: {overall_acc*100:.2f}%  ({len(all_labels)} images)")
print("=" * 70)
print("\nPer-class metrics:")
print(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1-score':>10} {'Support':>10}")
for i, name in enumerate(class_names):
    print(f"{name:<20} {precision[i]:>10.3f} {recall[i]:>10.3f} {f1[i]:>10.3f} {support[i]:>10d}")

print("\n" + report_text)

# ---------------- Save text + JSON report ----------------
with open(os.path.join(RESULTS_DIR, "test_report.txt"), "w") as f:
    f.write(f"Overall Test Accuracy: {overall_acc*100:.2f}%\n")
    f.write(f"Total test images: {len(all_labels)}\n\n")
    f.write(report_text)

with open(os.path.join(RESULTS_DIR, "test_report.json"), "w") as f:
    json.dump({
        "overall_accuracy": overall_acc,
        "total_test_images": int(len(all_labels)),
        "per_class": report_dict,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }, f, indent=2)

# ---------------- Confusion matrix heatmap ----------------
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(NUM_CLASSES))
ax.set_yticks(range(NUM_CLASSES))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)
ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")
ax.set_title(f"Confusion Matrix — Test Accuracy: {overall_acc*100:.2f}%")

# annotate each cell with its count
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        color = "white" if cm[i, j] > cm.max() / 2 else "black"
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8)

fig.colorbar(im, ax=ax)
plt.tight_layout()
cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
print(f"\nConfusion matrix saved to {cm_path}")
print(f"Full report saved to {os.path.join(RESULTS_DIR, 'test_report.txt')} "
      f"and {os.path.join(RESULTS_DIR, 'test_report.json')}")
