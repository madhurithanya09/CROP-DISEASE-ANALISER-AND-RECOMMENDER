"""
================================================================
  CROP DISEASE ANALYSER & FERTILISER RECOMMENDER
  FILE 1: train_model.py
================================================================
FOLDER STRUCTURE REQUIRED:
  C:\Python_project\procodenew\
  ├── train\
  │   ├── Apple___Apple_scab\
  │   ├── Apple___Black_rot\
  │   ├── Apple___Cedar_apple_rust\
  │   ├── Apple___healthy\
  │   ├── Blueberry___healthy\
  │   ├── Cherry_(including_sour)___Powdery_mildew\
  │   ├── Cherry_(including_sour)___healthy\
  │   ├── Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot\
  │   ├── Corn_(maize)___Common_rust_\
  │   ├── Corn_(maize)___Northern_Leaf_Blight\
  │   ├── Corn_(maize)___healthy\
  │   ├── Grape___Black_rot\
  │   ├── Grape___Esca_(Black_Measles)\
  │   ├── Grape___Leaf_blight_(Isariopsis_Leaf_Spot)\
  │   ├── Grape___healthy\
  │   ├── Orange___Haunglongbing_(Citrus_greening)\
  │   ├── Peach___Bacterial_spot\
  │   ├── Peach___healthy\
  │   ├── Pepper,_bell___Bacterial_spot\
  │   ├── Pepper,_bell___healthy\
  │   ├── Potato___Early_blight\
  │   ├── Potato___Late_blight\
  │   ├── Potato___healthy\
  │   ├── Raspberry___healthy\
  │   ├── Soybean___healthy\
  │   ├── Squash___Powdery_mildew\
  │   ├── Strawberry___Leaf_scorch\
  │   ├── Strawberry___healthy\
  │   ├── Tomato___Bacterial_spot\
  │   ├── Tomato___Early_blight\
  │   ├── Tomato___Late_blight\
  │   ├── Tomato___Leaf_Mold\
  │   ├── Tomato___Septoria_leaf_spot\
  │   ├── Tomato___Spider_mites Two-spotted_spider_mite\
  │   ├── Tomato___Target_Spot\
  │   ├── Tomato___Tomato_Yellow_Leaf_Curl_Virus\
  │   ├── Tomato___Tomato_mosaic_virus\
  │   └── Tomato___healthy\
  ├── valid\   (same 38 folders as train)
  ├── train_model.py
  ├── validate_model.py
  ├── predict.py
  └── app.py

HOW TO RUN:
  1. Open Command Prompt
  2. cd C:\Python_project\procodenew
  3. python -m pip install torch torchvision numpy matplotlib seaborn scikit-learn pillow streamlit
  4. python train_model.py
================================================================
"""

import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe on Windows
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import EfficientNet_B2_Weights

# ================================================================
#  CONFIGURATION
#  train and valid folders are directly inside procodenew\
# ================================================================
BASE_DIR  = r"C:\Python_project\procodenew"   # <-- change this if your path differs

CFG = {
    "train_dir"   : os.path.join(BASE_DIR, "train"),
    "val_dir"     : os.path.join(BASE_DIR, "valid"),
    "output_dir"  : os.path.join(BASE_DIR, "model_output"),
    "img_size"    : 224,
    "batch_size"  : 32,
    "num_epochs"  : 25,
    "lr"          : 3e-4,
    "weight_decay": 1e-4,
    "num_workers" : 0,       # MUST be 0 on Windows — avoids multiprocessing errors
    "device"      : "cuda" if torch.cuda.is_available() else "cpu",
    "seed"        : 42,
}

# ── Verify folders exist before starting ──────────────────────────
for key in ("train_dir", "val_dir"):
    if not os.path.isdir(CFG[key]):
        print(f"\n[ERROR] Folder not found: {CFG[key]}")
        print("  Please check that your train\\ and valid\\ folders are inside:")
        print(f"  {BASE_DIR}")
        print("  Then update BASE_DIR in this file if needed.\n")
        raise SystemExit(1)

os.makedirs(CFG["output_dir"], exist_ok=True)
torch.manual_seed(CFG["seed"])

print("=" * 55)
print("  CROP DISEASE ANALYSER  --  Training")
print("=" * 55)
print(f"  Device     : {CFG['device'].upper()}")
print(f"  Train dir  : {CFG['train_dir']}")
print(f"  Val dir    : {CFG['val_dir']}")
print(f"  Output dir : {CFG['output_dir']}")
print(f"  Epochs     : {CFG['num_epochs']}")
print(f"  Batch size : {CFG['batch_size']}")
print("=" * 55 + "\n")

# ================================================================
#  DATA TRANSFORMS
# ================================================================
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(CFG["img_size"], scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3,
                           saturation=0.3, hue=0.1),
    transforms.RandomRotation(30),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(CFG["img_size"]),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# ================================================================
#  LOAD DATASET
# ================================================================
print("  Loading dataset...")
train_ds = datasets.ImageFolder(CFG["train_dir"], transform=train_tf)
val_ds   = datasets.ImageFolder(CFG["val_dir"],   transform=val_tf)

train_loader = DataLoader(
    train_ds,
    batch_size  = CFG["batch_size"],
    shuffle     = True,
    num_workers = CFG["num_workers"],   # 0 = no extra processes (safe on Windows)
    pin_memory  = (CFG["device"] == "cuda"),
)
val_loader = DataLoader(
    val_ds,
    batch_size  = CFG["batch_size"],
    shuffle     = False,
    num_workers = CFG["num_workers"],
    pin_memory  = (CFG["device"] == "cuda"),
)

NUM_CLASSES = len(train_ds.classes)
CLASS_NAMES = train_ds.classes

print(f"  Classes found  : {NUM_CLASSES}")
print(f"  Train images   : {len(train_ds):,}")
print(f"  Val   images   : {len(val_ds):,}\n")

# ── Save index → class name mapping (used by predict.py & app.py) ─
idx_to_class = {str(v): k for k, v in train_ds.class_to_idx.items()}
with open(os.path.join(CFG["output_dir"], "class_indices.json"), "w") as f:
    json.dump(idx_to_class, f, indent=2)
print("  Saved: class_indices.json\n")

# ================================================================
#  BUILD MODEL  (EfficientNet-B2, pretrained on ImageNet)
# ================================================================
def build_model(num_classes):
    m = models.efficientnet_b2(weights=EfficientNet_B2_Weights.DEFAULT)
    in_features = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(512, num_classes),
    )
    return m

model = build_model(NUM_CLASSES).to(CFG["device"])
print("  EfficientNet-B2 loaded (ImageNet pretrained).\n")

# ================================================================
#  LOSS  /  OPTIMISER  /  SCHEDULER
# ================================================================
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(),
                        lr=CFG["lr"],
                        weight_decay=CFG["weight_decay"])
scheduler = CosineAnnealingLR(optimizer,
                               T_max=CFG["num_epochs"],
                               eta_min=1e-6)

# ================================================================
#  TRAINING LOOP
# ================================================================
history  = {"train_loss": [], "val_loss": [],
            "train_acc":  [], "val_acc":  []}
best_acc = 0.0

def run_epoch(loader, training=True):
    model.train() if training else model.eval()
    total_loss = correct = total = 0
    grad_ctx = torch.enable_grad() if training else torch.no_grad()
    with grad_ctx:
        for imgs, labels in loader:
            imgs   = imgs.to(CFG["device"])
            labels = labels.to(CFG["device"])
            if training:
                optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct    += (out.argmax(1) == labels).sum().item()
            total      += imgs.size(0)
    return total_loss / total, correct / total


print("  Starting training...\n")
for epoch in range(1, CFG["num_epochs"] + 1):
    t0 = time.time()
    tr_loss, tr_acc = run_epoch(train_loader, training=True)
    va_loss, va_acc = run_epoch(val_loader,   training=False)
    scheduler.step()

    history["train_loss"].append(tr_loss)
    history["val_loss"].append(va_loss)
    history["train_acc"].append(tr_acc)
    history["val_acc"].append(va_acc)

    saved = ""
    if va_acc > best_acc:
        best_acc = va_acc
        torch.save(model.state_dict(),
                   os.path.join(CFG["output_dir"], "best_model.pth"))
        saved = "  << SAVED"

    print(f"  Epoch [{epoch:02d}/{CFG['num_epochs']}]  "
          f"Loss {tr_loss:.4f}/{va_loss:.4f}  "
          f"Acc {tr_acc*100:.2f}%/{va_acc*100:.2f}%  "
          f"({time.time()-t0:.0f}s){saved}")

# ================================================================
#  SAVE FINAL FILES
# ================================================================
torch.save(model.state_dict(),
           os.path.join(CFG["output_dir"], "last_model.pth"))

with open(os.path.join(CFG["output_dir"], "history.json"), "w") as f:
    json.dump(history, f, indent=2)

cfg_save = {
    "train_dir"  : CFG["train_dir"],
    "val_dir"    : CFG["val_dir"],
    "output_dir" : CFG["output_dir"],
    "img_size"   : CFG["img_size"],
    "batch_size" : CFG["batch_size"],
    "num_epochs" : CFG["num_epochs"],
    "num_classes": NUM_CLASSES,
    "class_names": CLASS_NAMES,
    "device"     : str(CFG["device"]),
}
with open(os.path.join(CFG["output_dir"], "config.json"), "w") as f:
    json.dump(cfg_save, f, indent=2)

# ================================================================
#  PLOT TRAINING CURVES
# ================================================================
ep = range(1, CFG["num_epochs"] + 1)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(ep, history["train_loss"], label="Train Loss", color="royalblue")
axes[0].plot(ep, history["val_loss"],   label="Val Loss",   color="tomato")
axes[0].set_title("Loss per Epoch"); axes[0].legend(); axes[0].set_xlabel("Epoch")
axes[0].grid(True, alpha=0.3)

axes[1].plot(ep, [a*100 for a in history["train_acc"]], label="Train Acc", color="royalblue")
axes[1].plot(ep, [a*100 for a in history["val_acc"]],   label="Val Acc",   color="tomato")
axes[1].set_title("Accuracy (%)"); axes[1].legend(); axes[1].set_xlabel("Epoch")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(CFG["output_dir"], "training_curves.png")
plt.savefig(plot_path, dpi=150)
plt.close()

print(f"\n  Best Validation Accuracy : {best_acc*100:.2f}%")
print(f"  Model saved to           : {CFG['output_dir']}\\best_model.pth")
print(f"  Training curve saved     : {plot_path}")
print("\n  Training complete!")
print("  Next step --> python validate_model.py")
