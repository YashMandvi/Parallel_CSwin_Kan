import os
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from parallel_cswin_kan_classes import ParallelCSWinKANTransformer

# ---------------- Config ----------------
# dataset folder with train/, val/ (and test/) sub-folders, one sub-folder per class;
# set it with:  export DATA_DIR=/path/to/dataset
DATA_DIR = os.environ.get("DATA_DIR", "./dataset")
CHECKPOINT_DIR = "./checkpoints_parallel_kan"
LATEST_CKPT = os.path.join(CHECKPOINT_DIR, "checkpoint_latest.pth")
BEST_CKPT = os.path.join(CHECKPOINT_DIR, "best_kan.pth")
JSON_LOG_FILE = os.path.join(CHECKPOINT_DIR, "epoch_info.json")

NUM_CLASSES = 10
IMG_SIZE = 512
BATCH_SIZE = 8          # micro-batch size
ACCUM_STEPS = 8         # gradient accumulation: effective batch size = BATCH_SIZE * ACCUM_STEPS = 64
TOTAL_EPOCHS = 50
LR = 5e-4
WARMUP_EPOCHS = 5
EARLY_STOPPING_PATIENCE = 5   # stop if val_acc doesn't improve for this many epochs
PRINT_EVERY = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
print(f"Device: {DEVICE} | Effective batch size: {BATCH_SIZE * ACCUM_STEPS}")

# ---------------- Data Pipelines ----------------
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

val_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tf)
val_ds   = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=val_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

# ---------------- Model & Optimizer ----------------
model = ParallelCSWinKANTransformer(
    img_size=IMG_SIZE,
    in_chans=3,
    num_classes=NUM_CLASSES,
    embed_dim=64,
    depth=[2, 2, 6, 2],
    split_size=[1, 2, 8, 8],
    num_heads=[2, 4, 8, 16],
    kan_groups=4
).to(DEVICE)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)

def lr_lambda(current_epoch):
    if current_epoch < WARMUP_EPOCHS:
        return float(current_epoch + 1) / float(WARMUP_EPOCHS)
    return 0.5 * (1.0 + torch.cos(torch.tensor((current_epoch - WARMUP_EPOCHS) / (TOTAL_EPOCHS - WARMUP_EPOCHS) * 3.14159265))).item()

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
scaler = torch.amp.GradScaler('cuda')

# ---------------- Resume State & JSON Log Loader ----------------
start_epoch = 1
best_acc = 0.0
patience_counter = 0   # epochs since last val_acc improvement (for early stopping)
epoch_metrics_list = []

if os.path.exists(JSON_LOG_FILE):
    with open(JSON_LOG_FILE, "r") as f:
        try:
            epoch_metrics_list = json.load(f)
        except Exception:
            epoch_metrics_list = []

if os.path.exists(LATEST_CKPT):
    print(f"\n[+] Checkpoint detected! Resuming from {LATEST_CKPT}...")
    checkpoint_data = torch.load(LATEST_CKPT, map_location=DEVICE)
    model.load_state_dict(checkpoint_data["model_state"])
    optimizer.load_state_dict(checkpoint_data["optimizer_state"])
    scheduler.load_state_dict(checkpoint_data["scheduler_state"])
    scaler.load_state_dict(checkpoint_data["scaler_state"])
    start_epoch = checkpoint_data["epoch"] + 1
    best_acc = checkpoint_data.get("best_acc", 0.0)
    patience_counter = checkpoint_data.get("patience_counter", 0)
    print(f"[+] Resumed from Epoch {start_epoch}/{TOTAL_EPOCHS} "
          f"(Previous Best Val Acc: {best_acc:.2f}%, "
          f"epochs since improvement: {patience_counter}/{EARLY_STOPPING_PATIENCE})\n")
else:
    print("\n[!] Starting training from scratch (epoch 1)...\n")

# ---------------- Training & Validation Loops ----------------
def train_epoch(epoch):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    optimizer.zero_grad()
    epoch_start = time.time()
    total_batches = len(train_loader)

    for i, (imgs, labels) in enumerate(train_loader):
        imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)

        with torch.amp.autocast('cuda'):
            outputs = model(imgs)
            loss = criterion(outputs, labels) / ACCUM_STEPS

        scaler.scale(loss).backward()

        if (i + 1) % ACCUM_STEPS == 0 or (i + 1) == total_batches:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        running_loss += loss.item() * ACCUM_STEPS
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

        if (i + 1) % PRINT_EVERY == 0 or (i + 1) == total_batches:
            elapsed = time.time() - epoch_start
            batches_done = i + 1
            avg_batch_time = elapsed / batches_done
            remaining = avg_batch_time * (total_batches - batches_done)
            print(f"[Epoch {epoch:2d}] batch {batches_done:4d}/{total_batches:4d} | "
                  f"running_loss={running_loss/batches_done:.4f} | "
                  f"running_acc={100*correct/total:.2f}% | "
                  f"elapsed={elapsed/60:.1f}m | est. remaining={remaining/60:.1f}m",
                  flush=True)

    epoch_train_loss = running_loss / total_batches
    epoch_train_acc = correct / total
    return epoch_train_loss, epoch_train_acc

@torch.no_grad()
def validate(epoch):
    model.eval()
    correct, total, val_loss = 0, 0, 0.0

    for imgs, labels in val_loader:
        imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        with torch.amp.autocast('cuda'):
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            
        val_loss += loss.item()
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    epoch_val_loss = val_loss / len(val_loader)
    epoch_val_acc = correct / total
    print(f"[Epoch {epoch:2d}] ---> Validation Loss: {epoch_val_loss:.4f} | Validation Accuracy: {100*epoch_val_acc:.2f}%\n", flush=True)
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    return epoch_val_loss, epoch_val_acc

# ---------------- Main Loop ----------------
if __name__ == "__main__":
    prev_train_acc = epoch_metrics_list[-1]["train_acc"] if epoch_metrics_list else None
    prev_val_acc   = epoch_metrics_list[-1]["val_acc"] if epoch_metrics_list else None

    for epoch in range(start_epoch, TOTAL_EPOCHS + 1):
        train_loss, train_acc = train_epoch(epoch)
        val_loss, val_acc = validate(epoch)

        current_lr = optimizer.param_groups[0]['lr']

        # change of accuracy with respect to the previous epoch
        train_acc_diff = (train_acc - prev_train_acc) if prev_train_acc is not None else 0.0
        val_acc_diff   = (val_acc - prev_val_acc) if prev_val_acc is not None else 0.0
        
        prev_train_acc = train_acc
        prev_val_acc   = val_acc

        # per-epoch metrics, saved to epoch_info.json
        epoch_data = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "train_acc_diff": float(train_acc_diff),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "val_acc_diff": float(val_acc_diff),
            "learning_rate": float(current_lr)
        }
        epoch_metrics_list.append(epoch_data)

        # write the updated log file
        with open(JSON_LOG_FILE, "w") as f:
            json.dump(epoch_metrics_list, f, indent=4)

        scheduler.step()

        # Update best_acc FIRST, so the checkpoint we save (latest or best)
        # always reflects the true best-so-far, not a stale prior value.
        is_new_best = (100 * val_acc) > best_acc
        if is_new_best:
            best_acc = 100 * val_acc
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"  [Early stopping] no improvement for {patience_counter}/"
                  f"{EARLY_STOPPING_PATIENCE} epochs", flush=True)

        # Checkpoint serialization
        state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_acc": best_acc,
            "patience_counter": patience_counter,
        }
        torch.save(state, LATEST_CKPT)

        if is_new_best:
            torch.save(state, BEST_CKPT)
            print(f"  --> Saved new best checkpoint ({best_acc:.2f}%)\n", flush=True)

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\n[Early stopping] Validation accuracy hasn't improved for "
                  f"{EARLY_STOPPING_PATIENCE} consecutive epochs. Stopping at "
                  f"epoch {epoch}/{TOTAL_EPOCHS}.")
            break

    print(f"\nTraining completed. Peak Validation Accuracy: {best_acc:.2f}%")