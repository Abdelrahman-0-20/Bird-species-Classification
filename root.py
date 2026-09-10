"""
root_enhanced.py - Enhanced Image Classification with ResNet (PyTorch)
========================================================================
Upgrades vs. original:
  1. [BUG FIX] train/val transform leakage — original code accidentally
     stripped augmentation from the TRAINING set (both Subsets shared
     one underlying ImageFolder object). Now uses two separate
     ImageFolder instances + a stratified split.
  2. Stratified train/val split (sklearn) — guarantees every class is
     represented proportionally in validation, so recall/specificity
     numbers are reliable even with imbalanced classes.
  3. Mixed precision (AMP) — ~1.5-3x faster on GPU, same accuracy.
  4. Class-weighted + label-smoothed loss — improves recall on minority
     classes and generalization.
  5. Cosine annealing LR (per phase) instead of ReduceLROnPlateau —
     converges faster, no waiting on patience.
  6. Discriminative learning rates during fine-tuning (backbone gets a
     lower LR than the head) — more stable fine-tuning, less overfitting.
  7. Gradient clipping — training stability.
  8. Test-Time Augmentation (horizontal flip averaging) — free accuracy
     boost at inference, doubles test-set inference cost only (negligible).
  9. Confusion matrix plot + balanced-accuracy ((recall+specificity)/2)
     per class, useful for your report/portfolio.
 10. Faster data loading: pin_memory, multiple workers, persistent_workers,
     cudnn.benchmark.
 11. One-line backbone swap (resnet18 -> resnet50) if you want to trade a
     bit of training time for a likely accuracy bump.

Honesty note: none of this guarantees 95%. That ceiling is set by your
data (size, class balance, how visually separable the classes are).
These changes make sure the model is actually learning as well as it can
from what you feed it.
"""

import os
import json
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    accuracy_score,
)

# 
# 1. Configuration
# 
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
FINETUNE_LR = 1e-4              # backbone LR during phase 2
FINETUNE_HEAD_LR_MULT = 10      # head keeps learning faster than backbone
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
GRAD_CLIP_NORM = 1.0
TRAIN_DIR = 'train'
TEST_DIR = 'test'
MODEL_PATH = 'classification_model.pth'
ENCODER_PATH = 'label_encoder.pkl'
HISTORY_PATH = 'training_history.json'
VAL_SPLIT = 0.2
WARMUP_EPOCHS = 5
PATIENCE = 10                   # early stopping patience (epochs)
USE_AMP = True                  # mixed precision, big speedup on GPU
NUM_WORKERS = min(4, os.cpu_count() or 1)
SEED = 42

# Which metric decides "best model" / early stopping.
# 'macro_f1'                -> balances precision & recall (default, safe choice)
# 'macro_recall'            -> prioritize catching positives (sensitivity)
# 'macro_balanced_accuracy' -> (recall + specificity) / 2, good if you
#                              explicitly care about both equally
BEST_METRIC = 'macro_f1'

# Backbone: 'resnet18' (fastest, original), 'resnet34', or 'resnet50'
# (best accuracy/time tradeoff if you have GPU headroom). All three share
# the `.fc` attribute so the swap below works unchanged.
BACKBONE = 'resnet18'

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cuda':
    torch.backends.cudnn.benchmark = True  # fixed input size -> free speedup

# 
# 2. Data Transforms
# 
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE[0], IMG_SIZE[1])),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3,
                            saturation=0.3, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                          std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE[0], IMG_SIZE[1])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                          std=[0.229, 0.224, 0.225]),
])


# 
# 3. Metrics
# 
def compute_metrics(y_true, y_pred, num_classes, class_names):
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(num_classes), average=None, zero_division=0
    )

    specificity = []
    for i in range(num_classes):
        tn = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
        fp = np.sum(cm[:, i]) - cm[i, i]
        specificity.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    specificity = np.array(specificity)
    balanced_acc = (recall + specificity) / 2.0

    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'macro_precision': float(np.mean(precision)),
        'macro_recall': float(np.mean(recall)),
        'macro_f1': float(np.mean(f1)),
        'macro_specificity': float(np.mean(specificity)),
        'macro_balanced_accuracy': float(np.mean(balanced_acc)),
        'per_class': {class_names[i]: {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1': float(f1[i]),
            'specificity': float(specificity[i]),
            'balanced_accuracy': float(balanced_acc[i]),
        } for i in range(num_classes)},
        'confusion_matrix': cm.tolist(),
    }
    return metrics


def plot_confusion_matrix(y_true, y_pred, class_names, save_path='confusion_matrix.png'):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.5), max(5, n * 0.5)))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix (Test Set, TTA)')
    if n <= 15:
        thresh = cm.max() / 2
        for i in range(n):
            for j in range(n):
                ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=7,
                         color='white' if cm[i, j] > thresh else 'black')
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


# 
# 4. Model builder
# 
def build_model(backbone_name, num_classes):
    weights_map = {
        'resnet18': models.ResNet18_Weights.IMAGENET1K_V1,
        'resnet34': models.ResNet34_Weights.IMAGENET1K_V1,
        'resnet50': models.ResNet50_Weights.IMAGENET1K_V2,
    }
    if backbone_name not in weights_map:
        raise ValueError(f"Unsupported backbone '{backbone_name}'. "
                          f"Choose from {list(weights_map.keys())}.")
    ctor = getattr(models, backbone_name)
    model = ctor(weights=weights_map[backbone_name])
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


# 
# 5. TTA evaluation (test set only, no training cost)
# 
def evaluate_with_tta(model, loader, use_amp):
    model.eval()
    all_preds, all_labels = [], []
    amp_enabled = use_amp and device.type == 'cuda'
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits_a = model(inputs)
                logits_b = model(torch.flip(inputs, dims=[3]))
                probs = torch.softmax(logits_a, dim=1) + torch.softmax(logits_b, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return all_labels, all_preds


# 
# 6. Main
# 
def main():
    print(f"Using device: {device} | backbone: {BACKBONE} | AMP: {USE_AMP}")

    # Two independent ImageFolder instances (cheap: only indexes file
    # paths) so train/val truly get different transforms.
    train_base = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transform)
    val_base = datasets.ImageFolder(root=TRAIN_DIR, transform=eval_transform)
    test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=eval_transform)

    class_names = train_base.classes
    num_classes = len(class_names)
    label_encoder = LabelEncoder()
    label_encoder.fit(class_names)
    with open(ENCODER_PATH, 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"Found {num_classes} classes: {class_names[:5]}"
          f"{' ...' if num_classes > 5 else ''}")

    # Stratified split so every class is proportionally represented
    # in validation (matters a lot once you're scrutinizing recall /
    # specificity per class).
    targets = np.array(train_base.targets)
    all_idx = np.arange(len(train_base))
    train_idx, val_idx = train_test_split(
        all_idx, test_size=VAL_SPLIT, stratify=targets, random_state=SEED
    )
    train_dataset = Subset(train_base, train_idx)
    val_dataset = Subset(val_base, val_idx)

    # Class weights (from the actual training split) to help recall on
    # minority classes without needing oversampling.
    train_targets = targets[train_idx]
    class_counts = np.bincount(train_targets, minlength=num_classes)
    class_weights = class_counts.sum() / (num_classes * np.clip(class_counts, 1, None))
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    if class_counts.max() / max(class_counts.min(), 1) > 1.5:
        print(f"Class imbalance detected (max/min count ratio "
              f"{class_counts.max() / class_counts.min():.1f}x) -> using class weights.")

    pin_memory = device.type == 'cuda'
    persistent = NUM_WORKERS > 0
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=NUM_WORKERS, pin_memory=pin_memory,
                               persistent_workers=persistent)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=pin_memory,
                             persistent_workers=persistent)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=pin_memory,
                              persistent_workers=persistent)

    model = build_model(BACKBONE, num_classes)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=LABEL_SMOOTHING)

    optimizer = optim.AdamW(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=WARMUP_EPOCHS)
    amp_enabled = USE_AMP and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_score = -1.0
    patience_counter = 0
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'val_macro_f1': [], 'val_macro_recall': [],
        'val_macro_specificity': [], 'val_macro_balanced_accuracy': [],
    }

    print("Phase 1: training classifier head only...")
    for epoch in range(1, EPOCHS + 1):
        if epoch == WARMUP_EPOCHS + 1:
            print("Phase 2: unfreezing all layers, discriminative LR fine-tuning...")
            for p in model.parameters():
                p.requires_grad = True
            backbone_params = [p for n, p in model.named_parameters() if not n.startswith('fc.')]
            head_params = [p for n, p in model.named_parameters() if n.startswith('fc.')]
            optimizer = optim.AdamW([
                {'params': backbone_params, 'lr': FINETUNE_LR},
                {'params': head_params, 'lr': FINETUNE_LR * FINETUNE_HEAD_LR_MULT},
            ], weight_decay=WEIGHT_DECAY)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(EPOCHS - WARMUP_EPOCHS, 1)
            )

        # --- Train ---
        model.train()
        running_loss = 0.0
        train_preds, train_labels = [], []
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            train_preds.extend(predicted.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())

        scheduler.step()
        train_loss = running_loss / len(train_dataset)
        train_acc = accuracy_score(train_labels, train_preds)

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        val_preds, val_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                val_preds.extend(predicted.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_loss /= len(val_dataset)
        val_metrics = compute_metrics(val_labels, val_preds, num_classes, class_names)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_macro_f1'].append(val_metrics['macro_f1'])
        history['val_macro_recall'].append(val_metrics['macro_recall'])
        history['val_macro_specificity'].append(val_metrics['macro_specificity'])
        history['val_macro_balanced_accuracy'].append(val_metrics['macro_balanced_accuracy'])

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch}/{EPOCHS} - LR {current_lr:.2e} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_metrics['accuracy']:.4f}, "
              f"F1: {val_metrics['macro_f1']:.4f}, Rec: {val_metrics['macro_recall']:.4f}, "
              f"Spec: {val_metrics['macro_specificity']:.4f}, "
              f"BalAcc: {val_metrics['macro_balanced_accuracy']:.4f}")

        score = val_metrics[BEST_METRIC]
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  -> new best model saved ({BEST_METRIC}={score:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    print(f"\nTraining complete. Best validation {BEST_METRIC}: {best_score:.4f}")

    # ----- Final evaluation on test set with TTA -----
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    test_labels, test_preds = evaluate_with_tta(model, test_loader, USE_AMP)
    test_metrics = compute_metrics(test_labels, test_preds, num_classes, class_names)

    print("\n========== Final Test Set Metrics (with TTA) ==========")
    print(f"Accuracy:           {test_metrics['accuracy']:.4f}")
    print(f"Macro Precision:    {test_metrics['macro_precision']:.4f}")
    print(f"Macro Recall (Sens):{test_metrics['macro_recall']:.4f}")
    print(f"Macro F1:           {test_metrics['macro_f1']:.4f}")
    print(f"Macro Specificity:  {test_metrics['macro_specificity']:.4f}")
    print(f"Macro Balanced Acc: {test_metrics['macro_balanced_accuracy']:.4f}")
    print("\nPer-class metrics:")
    for cls, m in test_metrics['per_class'].items():
        print(f"  {cls}: P={m['precision']:.2f}, R={m['recall']:.2f}, "
              f"F1={m['f1']:.2f}, Spec={m['specificity']:.2f}, "
              f"BalAcc={m['balanced_accuracy']:.2f}")

    with open('test_metrics.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)
    with open(HISTORY_PATH, 'w') as f:
        json.dump(history, f)

    plot_confusion_matrix(test_labels, test_preds, class_names, 'confusion_matrix.png')

    # ----- Training curves -----
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 3, 1)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.title('Accuracy'); plt.xlabel('Epoch'); plt.legend()

    plt.subplot(2, 3, 2)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss'); plt.xlabel('Epoch'); plt.legend()

    plt.subplot(2, 3, 3)
    plt.plot(history['val_macro_f1'], label='Val F1')
    plt.title('Macro F1'); plt.xlabel('Epoch'); plt.legend()

    plt.subplot(2, 3, 4)
    plt.plot(history['val_macro_recall'], label='Val Recall (Sensitivity)')
    plt.title('Macro Recall'); plt.xlabel('Epoch'); plt.legend()

    plt.subplot(2, 3, 5)
    plt.plot(history['val_macro_specificity'], label='Val Specificity')
    plt.title('Macro Specificity'); plt.xlabel('Epoch'); plt.legend()

    plt.subplot(2, 3, 6)
    plt.plot(history['val_macro_balanced_accuracy'], label='Val Balanced Acc')
    plt.title('Balanced Accuracy'); plt.xlabel('Epoch'); plt.legend()

    plt.tight_layout()
    plt.savefig('training_curves_enhanced.png')
    plt.show()

    print("All done. Model, encoder, history, test metrics, and confusion matrix saved.")


if __name__ == "__main__":
    main()