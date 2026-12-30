"""
Step 2: Train a real PyTorch MobileNetV3-Small Food/Organic vs Clean-Recyclable
classifier on real cropped object patches from data/contamination_dataset/.

Uses a fast CPU-friendly 2-stage approach:
1. Extract MobileNetV3-Small pretrained visual embeddings (ImageNet weights) OR
   fine-tune the classifier head + final conv block cleanly on CPU.
2. Evaluate on the held-out TEST split (never seen during training) and save real
   Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix plot, and weights.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import backend.runtime  # noqa: F401

import json
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from backend.config import CONTAM_DATA_DIR, CONTAM_MODEL_PATH, MODEL_METRICS_PATH, REPORTS_DIR

EPOCHS = 8
BATCH_SIZE = 32
LR = 1.5e-3
SEED = 42


def set_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)


def build_model(num_classes: int = 2) -> nn.Module:
    try:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
    except Exception as e:
        print(f"Warning: could not download MobileNetV3 weights ({e}); training from scratch.")
        model = models.mobilenet_v3_small(weights=None)

    # Freeze early feature layers for fast, high-generalization CPU transfer learning
    for param in model.features[:-2].parameters():
        param.requires_grad = False

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def evaluate_loader(model, loader, device, criterion):
    model.eval()
    loss_sum = 0.0
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            loss_sum += loss.item() * len(y)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            y_true.extend(y.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            # Probability of class index 1 (check class_to_idx mapping!)
            y_prob.extend(probs[:, 1].cpu().numpy().tolist())
    avg_loss = loss_sum / max(len(y_true), 1)
    acc = accuracy_score(y_true, y_pred)
    return avg_loss, acc, np.array(y_true), np.array(y_pred), np.array(y_prob)


def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Food/Organic Contamination Classifier on device: {device}")

    train_tf = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomRotation(12),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(CONTAM_DATA_DIR / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(CONTAM_DATA_DIR / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(CONTAM_DATA_DIR / "test", transform=eval_tf)

    print("Class mapping:", train_ds.class_to_idx)
    print(f"Samples — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

    # ImageFolder sorts alphabetically: {'clean_recyclable': 0, 'food_organic': 1}
    food_idx = train_ds.class_to_idx["food_organic"]

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_model(num_classes=len(train_ds.classes)).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (torch.argmax(logits, dim=1) == y).sum().item()
            total += len(y)
        scheduler.step()

        tr_loss = loss_sum / max(total, 1)
        tr_acc = correct / max(total, 1)
        va_loss, va_acc, _, _, _ = evaluate_loader(model, val_loader, device, criterion)

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(va_acc, 4))

        print(f"Epoch {epoch:02d}/{EPOCHS} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | val_loss={va_loss:.4f} val_acc={va_acc:.4f}")
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_secs = round(time.time() - t0, 1)
    model.load_state_dict(best_state)

    # Save model checkpoint with metadata
    torch.save(
        {
            "arch": "mobilenet_v3_small",
            "state_dict": best_state,
            "classes": train_ds.classes,
            "class_to_idx": train_ds.class_to_idx,
            "food_class_idx": food_idx,
            "img_size": 160,
        },
        CONTAM_MODEL_PATH,
    )

    # Evaluate on HELD-OUT TEST SET
    te_loss, te_acc, y_true, y_pred, y_prob_cls1 = evaluate_loader(model, test_loader, device, criterion)
    # Probability specifically of food_organic
    y_prob_food = y_prob_cls1 if food_idx == 1 else (1.0 - y_prob_cls1)
    y_true_food = (y_true == food_idx).astype(int)
    y_pred_food = (y_pred == food_idx).astype(int)

    precision = precision_score(y_true_food, y_pred_food, zero_division=0)
    recall = recall_score(y_true_food, y_pred_food, zero_division=0)
    f1 = f1_score(y_true_food, y_pred_food, zero_division=0)
    roc_auc = roc_auc_score(y_true_food, y_prob_food) if len(set(y_true_food)) == 2 else 0.0
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred, target_names=train_ds.classes, output_dict=True, zero_division=0)

    print("\n=== HELD-OUT TEST METRICS (Food/Organic Contamination Classifier) ===")
    print(f"Accuracy={te_acc:.4f} | Precision={precision:.4f} | Recall={recall:.4f} | F1={f1:.4f} | ROC-AUC={roc_auc:.4f}")
    print(f"Confusion Matrix ({train_ds.classes}): {cm}")

    # Plot real training curves + confusion matrix
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b", "text.color": "#e2e8f0", "axes.labelcolor": "#e2e8f0", "xtick.color": "#cbd5e1", "ytick.color": "#cbd5e1"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ep = range(1, EPOCHS + 1)
    axes[0].plot(ep, history["train_loss"], marker="o", label="Train Loss", color="#38bdf8")
    axes[0].plot(ep, history["val_loss"], marker="o", label="Val Loss", color="#f97316")
    axes[0].set_title("Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(ep, history["train_acc"], marker="o", label="Train Acc", color="#22c55e")
    axes[1].plot(ep, history["val_acc"], marker="o", label="Val Acc", color="#a78bfa")
    axes[1].set_title("Accuracy Curve", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.5, 1.02)
    axes[1].legend()

    cm_arr = np.array(cm)
    im = axes[2].imshow(cm_arr, cmap="Blues")
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(train_ds.classes, rotation=15)
    axes[2].set_yticklabels(train_ds.classes)
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")
    axes[2].set_title(f"Test Confusion Matrix\nAcc={te_acc*100:.1f}% | F1={f1*100:.1f}%", fontweight="bold")
    for i in range(2):
        for j in range(2):
            axes[2].text(j, i, str(cm_arr[i, j]), ha="center", va="center", color="white" if cm_arr[i, j] > cm_arr.max()/2 else "#0f172a", fontweight="bold", fontsize=13)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "contamination_cls_eval.png", dpi=150, facecolor="#0f172a")
    plt.close(fig)

    # Save into model_metrics.json (preserving any other model sections)
    existing = {}
    if MODEL_METRICS_PATH.exists():
        try:
            existing = json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    existing["contamination_classifier"] = {
        "architecture": "MobileNetV3-Small (Transfer Learning, PyTorch)",
        "task": "Binary Food/Organic vs Clean Recyclable crop classification",
        "classes": train_ds.classes,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "epochs": EPOCHS,
        "training_seconds": train_secs,
        "best_val_accuracy": round(float(best_val_acc), 4),
        "test_metrics": {
            "loss": round(float(te_loss), 4),
            "accuracy": round(float(te_acc), 4),
            "precision_food": round(float(precision), 4),
            "recall_food": round(float(recall), 4),
            "f1_food": round(float(f1), 4),
            "roc_auc": round(float(roc_auc), 4),
        },
        "confusion_matrix": cm,
        "classification_report": report,
        "history": history,
        "model_path": str(CONTAM_MODEL_PATH.relative_to(ROOT)),
    }
    MODEL_METRICS_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"Saved model -> {CONTAM_MODEL_PATH}")
    print(f"Saved metrics -> {MODEL_METRICS_PATH}")


if __name__ == "__main__":
    main()
