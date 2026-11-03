"""
================================================================
  CROP DISEASE ANALYSER & FERTILISER RECOMMENDER
  FILE 2: validate_model.py
================================================================
Run AFTER train_model.py finishes.

HOW TO RUN:
  cd C:\Python_project\procodenew
  python validate_model.py

OUTPUTS saved to model_output\:
  classification_report.txt
  confusion_matrix.png
  top_errors.txt
================================================================
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import EfficientNet_B2_Weights
from sklearn.metrics import classification_report, confusion_matrix

# ================================================================
#  LOAD CONFIG SAVED BY train_model.py
# ================================================================
BASE_DIR  = r"C:\Python_project\procodenew"
MODEL_DIR = os.path.join(BASE_DIR, "model_output")

if not os.path.exists(os.path.join(MODEL_DIR, "best_model.pth")):
    print("\n[ERROR] best_model.pth not found in model_output\\")
    print("  Please run train_model.py first!\n")
    raise SystemExit(1)

with open(os.path.join(MODEL_DIR, "config.json")) as f:
    cfg = json.load(f)

with open(os.path.join(MODEL_DIR, "class_indices.json")) as f:
    idx_to_class = json.load(f)

CLASS_NAMES = [idx_to_class[str(i)] for i in range(cfg["num_classes"])]
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 55)
print("  CROP DISEASE ANALYSER  --  Validation")
print("=" * 55)
print(f"  Device   : {DEVICE.upper()}")
print(f"  Classes  : {cfg['num_classes']}")
print(f"  Val dir  : {cfg['val_dir']}")
print("=" * 55 + "\n")

# ================================================================
#  LOAD MODEL
# ================================================================
def build_model(num_classes):
    m = models.efficientnet_b2(weights=None)
    in_features = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(512, num_classes),
    )
    return m

model = build_model(cfg["num_classes"])
model.load_state_dict(
    torch.load(os.path.join(MODEL_DIR, "best_model.pth"),
               map_location=DEVICE)
)
model = model.to(DEVICE).eval()
print("  Model loaded successfully.\n")

# ================================================================
#  VALIDATION DATALOADER
# ================================================================
val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

val_ds     = datasets.ImageFolder(cfg["val_dir"], transform=val_tf)
val_loader = DataLoader(val_ds, batch_size=32,
                        shuffle=False, num_workers=0, pin_memory=False)

# ================================================================
#  RUN INFERENCE
# ================================================================
all_preds  = []
all_labels = []
all_probs  = []

print("  Running inference on validation set...")
with torch.no_grad():
    for batch_idx, (imgs, labels) in enumerate(val_loader):
        imgs   = imgs.to(DEVICE)
        logits = model(imgs)
        probs  = F.softmax(logits, dim=1).cpu().numpy()
        preds  = logits.argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
        all_probs.extend(probs)
        if (batch_idx + 1) % 20 == 0:
            print(f"    Processed {(batch_idx+1)*32:,} images...")

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs  = np.array(all_probs)

# ================================================================
#  1. ACCURACY
# ================================================================
top1_acc = (all_preds == all_labels).mean() * 100

top5_correct = 0
for i in range(len(all_labels)):
    top5 = np.argsort(all_probs[i])[::-1][:5]
    if all_labels[i] in top5:
        top5_correct += 1
top5_acc = top5_correct / len(all_labels) * 100

print(f"\n  Top-1 Accuracy : {top1_acc:.2f}%")
print(f"  Top-5 Accuracy : {top5_acc:.2f}%\n")

# ================================================================
#  2. PER-CLASS CLASSIFICATION REPORT
# ================================================================
report = classification_report(
    all_labels, all_preds,
    target_names=CLASS_NAMES,
    digits=4
)
print(report)

report_path = os.path.join(MODEL_DIR, "classification_report.txt")
with open(report_path, "w") as f:
    f.write(f"Top-1 Accuracy : {top1_acc:.2f}%\n")
    f.write(f"Top-5 Accuracy : {top5_acc:.2f}%\n\n")
    f.write(report)
print(f"  Saved: {report_path}")

# ================================================================
#  3. CONFUSION MATRIX
# ================================================================
cm      = confusion_matrix(all_labels, all_preds)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

short_names = [c.split("___")[-1].replace("_", " ")[:14]
               for c in CLASS_NAMES]

sz  = max(16, cfg["num_classes"] * 0.45)
fig, ax = plt.subplots(figsize=(sz, sz))
sns.heatmap(
    cm_norm, annot=True, fmt=".0f", cmap="YlOrRd",
    xticklabels=short_names, yticklabels=short_names,
    linewidths=0.3, ax=ax
)
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("True",      fontsize=12)
ax.set_title("Confusion Matrix  (row-normalised %)", fontsize=14)
plt.xticks(rotation=45, ha="right", fontsize=7)
plt.yticks(rotation=0,  fontsize=7)
plt.tight_layout()

cm_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"  Saved: {cm_path}")

# ================================================================
#  4. TOP CONFUSED PAIRS
# ================================================================
cm_off = cm.copy()
np.fill_diagonal(cm_off, 0)
flat   = np.argsort(cm_off.ravel())[::-1][:10]

lines = ["Top-10 Most Confused Pairs\n", "=" * 60 + "\n"]
for idx in flat:
    true_cls = CLASS_NAMES[idx // cfg["num_classes"]]
    pred_cls = CLASS_NAMES[idx  % cfg["num_classes"]]
    count    = int(cm_off.ravel()[idx])
    if count > 0:
        lines.append(f"\nTrue      : {true_cls}\n"
                     f"Predicted : {pred_cls}\n"
                     f"Count     : {count} times\n")

err_path = os.path.join(MODEL_DIR, "top_errors.txt")
with open(err_path, "w") as f:
    f.writelines(lines)
print(f"  Saved: {err_path}")

print(f"\n  Validation complete!")
print(f"  All outputs saved in: {MODEL_DIR}")
print("\n  Next step --> streamlit run app.py")
