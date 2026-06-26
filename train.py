"""Transfer-learning training for the HAM10000 benign-vs-malignant classifier.

Run order in Colab:
    import train
    model = train.run(epochs=10)
"""
import os
import time
import torch
import torch.nn as nn
from torchvision import models

import data_loader

# Where to save the best checkpoint (persists in Drive).
CKPT_PATH = "/content/drive/MyDrive/medical-bias/best_model.pt"
BENIGN, MALIGNANT = 0, 1


def build_model(backbone="resnet50", freeze_backbone=True):
    """Pretrained backbone with a fresh 2-class head.

    freeze_backbone=True trains ONLY the new head first (fast, stable on a small
    medical set). You can unfreeze later for fine-tuning.
    """
    if backbone == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        in_feats = net.fc.in_features
        if freeze_backbone:
            for p in net.parameters():
                p.requires_grad = False
        net.fc = nn.Linear(in_feats, 2)  # new head is trainable by default
    elif backbone == "densenet121":
        net = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        in_feats = net.classifier.in_features
        if freeze_backbone:
            for p in net.parameters():
                p.requires_grad = False
        net.classifier = nn.Linear(in_feats, 2)
    else:
        raise ValueError("backbone must be 'resnet50' or 'densenet121'")
    return net


@torch.no_grad()
def evaluate(model, loader, device):
    """Return a metrics dict. Sensitivity (malignant recall) is the headline number
    for this task: a missed cancer is the dangerous error, and accuracy hides it."""
    model.eval()
    tp = fp = tn = fn = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        tp += int(((preds == MALIGNANT) & (labels == MALIGNANT)).sum())
        fp += int(((preds == MALIGNANT) & (labels == BENIGN)).sum())
        tn += int(((preds == BENIGN) & (labels == BENIGN)).sum())
        fn += int(((preds == BENIGN) & (labels == MALIGNANT)).sum())
    total = tp + fp + tn + fn
    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "sensitivity_malignant": tp / (tp + fn) if (tp + fn) else 0.0,
        "specificity_benign": tn / (tn + fp) if (tn + fp) else 0.0,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def run(backbone="resnet50", epochs=10, lr=1e-3, batch_size=32,
        freeze_backbone=True, use_weighted_sampler=True,
        data_root=data_loader.DEFAULT_DATA_ROOT):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    loaders, info = data_loader.build_ham10000_dataloaders(
        data_root=data_root, batch_size=batch_size,
        use_weighted_sampler=use_weighted_sampler)
    print("Data:", info["split_sizes"], "| class_weights:", info["class_weights"])

    model = build_model(backbone, freeze_backbone).to(device)

    # Class-weighted loss so malignant errors cost more (handles the imbalance).
    class_weights = torch.tensor(info["class_weights"], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)

    best_sens = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for images, labels in loaders["train"]:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
        train_loss = running / max(1, len(loaders["train"]))
        val = evaluate(model, loaders["val"], device)
        dt = time.time() - t0
        print(f"epoch {epoch:2d} | loss {train_loss:.3f} | "
              f"val acc {val['accuracy']:.3f} | "
              f"val sensitivity(malignant) {val['sensitivity_malignant']:.3f} | "
              f"val specificity {val['specificity_benign']:.3f} | {dt:.0f}s")

        # Save by BALANCED ACCURACY = mean(sensitivity, specificity). This rewards a
        # model that is good at BOTH catching cancer and not crying wolf, instead of
        # one that maxes sensitivity by flagging everything.
        bal_acc = 0.5 * (val["sensitivity_malignant"] + val["specificity_benign"])
        if bal_acc > best_sens:
            best_sens = bal_acc
            os.makedirs(os.path.dirname(CKPT_PATH), exist_ok=True)
            torch.save({"model_state": model.state_dict(),
                        "backbone": backbone, "epoch": epoch, "val": val}, CKPT_PATH)
            print(f"   saved best -> {CKPT_PATH} (balanced_acc {best_sens:.3f})")

    print("\nFinal test-set evaluation:")
    test = evaluate(model, loaders["test"], device)
    print(test)
    return model
