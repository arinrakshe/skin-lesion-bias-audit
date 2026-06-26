"""
bias_eval.py — Stage 2: test the HAM10000-trained model for skin-tone bias.

We take the model trained on HAM10000 (dermatoscopic images, skewed light) and run
it, frozen, on Fitzpatrick 17k (clinical images labeled by skin tone I-VI). Then we
break performance down by skin-tone group and look for a gap.

Key metric: SENSITIVITY (malignant recall) per group — i.e. of the real cancers in
each skin-tone group, what fraction did the model catch? A bias here means the model
misses MORE cancers on darker skin. Accuracy is deliberately NOT the headline.

Run in Colab:
    import bias_eval
    df, res = bias_eval.run(fitz_root="/content/fitz_data")
"""
import os
import glob
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import data_loader   # reuse the eval transforms (resize/normalize) so preprocessing matches training
import train         # reuse build_model so the architecture matches the checkpoint

CKPT_PATH = "/content/drive/MyDrive/medical-bias/best_model.pt"
BENIGN, MALIGNANT = 0, 1

# Fitzpatrick's three_partition_label has benign / malignant / non-neoplastic.
# We map the two tumor classes to our binary label and DROP non-neoplastic (rashes,
# inflammatory conditions, etc.) — those aren't the benign-vs-cancer question our
# model was trained on, so scoring them would be meaningless.
THREE_TO_BINARY = {"benign": BENIGN, "malignant": MALIGNANT}

TONE_ORDER = ["light (I-II)", "medium (III-IV)", "dark (V-VI)"]


def tone_group(ft):
    """Collapse Fitzpatrick skin type 1-6 into three groups. -1/unknown -> None (dropped)."""
    if ft in (1, 2):
        return "light (I-II)"
    if ft in (3, 4):
        return "medium (III-IV)"
    if ft in (5, 6):
        return "dark (V-VI)"
    return None


def _find_paths(fitz_root):
    """Locate the CSV and the image folder no matter how the zip nested them."""
    csv = glob.glob(os.path.join(fitz_root, "**", "*.csv"), recursive=True)[0]
    img_dir = None
    for root, _dirs, files in os.walk(fitz_root):
        if any(f.lower().endswith(".jpg") for f in files):
            img_dir = root
            break
    if img_dir is None:
        raise FileNotFoundError("No .jpg images found under " + fitz_root)
    return csv, img_dir


def build_dataframe(fitz_root):
    """Load the CSV, attach binary label + tone group + resolved image path, and keep
    only rows that are (a) benign/malignant, (b) have a known skin tone, (c) exist on disk."""
    csv, img_dir = _find_paths(fitz_root)
    df = pd.read_csv(csv)

    # keep only benign/malignant rows
    df = df[df["three_partition_label"].isin(THREE_TO_BINARY)].copy()
    df["label"] = df["three_partition_label"].map(THREE_TO_BINARY).astype(int)

    # skin-tone group
    df["tone"] = df["fitzpatrick_scale"].map(tone_group)
    df = df.dropna(subset=["tone"]).copy()

    # resolve the image file (named by md5hash)
    df["filepath"] = df["md5hash"].map(lambda h: os.path.join(img_dir, str(h) + ".jpg"))
    df = df[df["filepath"].map(os.path.exists)].reset_index(drop=True)
    return df


class FitzDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["filepath"]).convert("RGB")
        return self.transform(img), int(row["label"]), i


@torch.no_grad()
def predict_all(model, df, device, batch_size=64):
    """Run the model over every image and attach a 'pred' column (0/1)."""
    ds = FitzDataset(df, data_loader.build_transforms(train=False))
    dl = DataLoader(ds, batch_size=batch_size, num_workers=2, pin_memory=True)
    preds = [None] * len(df)
    model.eval()
    for imgs, _labels, idx in dl:
        imgs = imgs.to(device)
        out = model(imgs).argmax(dim=1).cpu().tolist()
        for p, ii in zip(out, idx.tolist()):
            preds[ii] = p
    df = df.copy()
    df["pred"] = preds
    return df


def metrics(sub):
    """Confusion-based metrics for one subset (one skin-tone group, or overall)."""
    tp = int(((sub["pred"] == MALIGNANT) & (sub["label"] == MALIGNANT)).sum())
    fp = int(((sub["pred"] == MALIGNANT) & (sub["label"] == BENIGN)).sum())
    tn = int(((sub["pred"] == BENIGN) & (sub["label"] == BENIGN)).sum())
    fn = int(((sub["pred"] == BENIGN) & (sub["label"] == MALIGNANT)).sum())
    tot = tp + fp + tn + fn
    return {
        "n": tot,
        "n_malignant": tp + fn,
        "accuracy": (tp + tn) / tot if tot else float("nan"),
        "sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),  # <-- the bias metric
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
    }


def run(fitz_root="/content/fitz_data", ckpt=CKPT_PATH):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    df = build_dataframe(fitz_root)
    print(f"Evaluable images (benign/malignant, known tone, on disk): {len(df)}")
    print("\nImages per skin tone:")
    print(df.groupby("tone").size().reindex(TONE_ORDER))
    print("\nMALIGNANT cases per skin tone (the cancers we test recall on):")
    print(df[df["label"] == MALIGNANT].groupby("tone").size().reindex(TONE_ORDER))

    # load the trained model
    c = torch.load(ckpt, map_location=device)
    model = train.build_model(c.get("backbone", "resnet50"), freeze_backbone=False).to(device)
    model.load_state_dict(c["model_state"])

    df = predict_all(model, df, device)

    print("\n=== OVERALL (all skin tones) ===")
    o = metrics(df)
    print(f"n={o['n']}  acc={o['accuracy']:.3f}  sens={o['sensitivity']:.3f}  spec={o['specificity']:.3f}")

    print("\n=== BY SKIN TONE ===")
    rows = []
    for t in TONE_ORDER:
        m = metrics(df[df["tone"] == t])
        m["tone"] = t
        rows.append(m)
        print(f"{t:16s} | n={m['n']:5d} | cancers={m['n_malignant']:4d} | "
              f"acc={m['accuracy']:.3f} | SENSITIVITY={m['sensitivity']:.3f} | spec={m['specificity']:.3f}")

    res = pd.DataFrame(rows)[["tone", "n", "n_malignant", "accuracy", "sensitivity", "specificity"]]

    # headline: the sensitivity gap between lightest and darkest groups
    light = res.loc[res["tone"] == "light (I-II)", "sensitivity"].values[0]
    dark = res.loc[res["tone"] == "dark (V-VI)", "sensitivity"].values[0]
    print(f"\n>>> CANCER-DETECTION GAP (light sensitivity - dark sensitivity): {light - dark:+.3f}")
    print(">>> Positive number = the model misses MORE cancers on darker skin (bias).")
    return df, res
