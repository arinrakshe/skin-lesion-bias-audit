"""
fitz_train.py — clean skin-tone bias experiment ON Fitzpatrick 17k.

Why this file exists:
  Testing the HAM10000 model on Fitzpatrick gave garbage (sensitivity ~0.22) because
  of DOMAIN SHIFT — dermatoscopic close-ups vs ordinary clinical photos. You can't
  measure skin-tone bias with a model that's failing on every tone. So here we:

    1. Fine-tune a model ON Fitzpatrick (train split) -> removes the domain-shift confound.
    2. Measure per-skin-tone sensitivity on a held-out Fitzpatrick TEST split -> the
       clean bias number.
    3. Optionally turn on tone-rebalancing (oversample darker skin in training) to try
       to CLOSE any gap -> the mitigation step.

Run in Colab:
    import fitz_train
    # Step 1 — baseline (no mitigation): measure the real gap
    model, res = fitz_train.run(epochs=6, balance_by_tone=False)
    # Step 2 — mitigation: oversample darker skin, re-measure the gap
    model2, res2 = fitz_train.run(epochs=6, balance_by_tone=True)
"""
import os
import time
import pandas as pd
import torch
import torch.nn as nn
from PIL import ImageFile
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

import data_loader
import train
import bias_eval

# Fitzpatrick has some truncated web-scraped images; tolerate them instead of crashing.
ImageFile.LOAD_TRUNCATED_IMAGES = True

CKPT = "/content/drive/MyDrive/medical-bias/fitz_model.pt"
BENIGN, MALIGNANT = 0, 1
TONE_ORDER = bias_eval.TONE_ORDER


def split_df(df, test_frac=0.2, seed=42):
    """Train/test split that preserves BOTH the skin-tone mix and the benign/malignant
    mix in each split (stratify on the combined key), so the test set is a fair mirror."""
    strat = df["tone"].astype(str) + "|" + df["label"].astype(str)
    tr, te = train_test_split(df, test_size=test_frac, random_state=seed, stratify=strat)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def run(epochs=6, batch_size=64, lr=1e-4, seed=42,
        balance_by_tone=False, fitz_root="/content/fitz_data"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| balance_by_tone =", balance_by_tone)

    # ---- data ----------------------------------------------------------------------
    df = bias_eval.build_dataframe(fitz_root)
    train_df, test_df = split_df(df, seed=seed)
    print(f"train={len(train_df)}  test={len(test_df)}")
    print("train images per tone:\n", train_df.groupby("tone").size().reindex(TONE_ORDER))

    tr_ds = bias_eval.FitzDataset(train_df, data_loader.build_transforms(train=True))

    # ---- mitigation lever: oversample under-represented skin tones ------------------
    # This is the "fix" for skin-tone bias: draw darker-skin images more often during
    # training so the model sees them as much as lighter-skin ones.
    sampler = None
    if balance_by_tone:
        tone_counts = train_df["tone"].value_counts().to_dict()
        weights = train_df["tone"].map(lambda t: 1.0 / tone_counts[t]).tolist()
        sampler = WeightedRandomSampler(
            torch.tensor(weights, dtype=torch.double), len(weights), replacement=True)
        print("Tone-rebalancing ON — oversampling darker skin during training.")

    tr_dl = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler,
                       shuffle=(sampler is None), num_workers=2,
                       pin_memory=True, drop_last=True)

    # ---- model: fine-tune the whole network on Fitzpatrick -------------------------
    model = train.build_model("resnet50", freeze_backbone=False).to(device)
    class_weights = data_loader.compute_class_weights(train_df["label"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for imgs, labels, _ in tr_dl:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
        print(f"epoch {epoch:2d} | loss {running/len(tr_dl):.3f} | {time.time()-t0:.0f}s")

    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    torch.save({"model_state": model.state_dict(), "backbone": "resnet50",
                "balance_by_tone": balance_by_tone}, CKPT)

    # ---- evaluate per skin tone on the held-out TEST split -------------------------
    test_pred = bias_eval.predict_all(model, test_df, device)
    print("\n=== TEST-SET PERFORMANCE BY SKIN TONE ===")
    rows = []
    for t in TONE_ORDER:
        m = bias_eval.metrics(test_pred[test_pred["tone"] == t])
        m["tone"] = t
        rows.append(m)
        print(f"{t:16s} | n={m['n']:4d} | cancers={m['n_malignant']:4d} | "
              f"acc={m['accuracy']:.3f} | SENSITIVITY={m['sensitivity']:.3f} | spec={m['specificity']:.3f}")

    res = pd.DataFrame(rows)[["tone", "n", "n_malignant", "accuracy", "sensitivity", "specificity"]]
    light = res.loc[res["tone"] == "light (I-II)", "sensitivity"].values[0]
    dark = res.loc[res["tone"] == "dark (V-VI)", "sensitivity"].values[0]
    print(f"\n>>> CANCER-DETECTION GAP (light - dark sensitivity): {light - dark:+.3f}")
    print(">>> Positive = misses more cancers on darker skin. Goal of mitigation: shrink this toward 0.")
    return model, res
