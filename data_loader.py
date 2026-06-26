"""HAM10000 benign-vs-malignant data pipeline (compact)."""
import os
from collections import Counter
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

# 7 dx categories -> binary. Malignant/pre-malignant = 1, benign = 0.
DX_TO_BINARY = {"akiec": 1, "bcc": 1, "mel": 1, "nv": 0, "bkl": 0, "df": 0, "vasc": 0}
BENIGN, MALIGNANT = 0, 1
DEFAULT_DATA_ROOT = "/content/drive/MyDrive/medical-bias/ham10000"
DEFAULT_IMAGE_SUBDIRS = ("HAM10000_images_part_1", "HAM10000_images_part_2")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224


def load_metadata(data_root=DEFAULT_DATA_ROOT, image_subdirs=DEFAULT_IMAGE_SUBDIRS):
    csv_path = os.path.join(data_root, "HAM10000_metadata.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError("Could not find " + csv_path)
    df = pd.read_csv(csv_path)
    df["label"] = df["dx"].map(DX_TO_BINARY).astype(int)
    # Index image folders once (Drive per-file stat() is very slow).
    image_index = {}
    for subdir in image_subdirs:
        folder = os.path.join(data_root, subdir)
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            stem, ext = os.path.splitext(fname)
            if ext.lower() in (".jpg", ".jpeg", ".png"):
                image_index[stem] = os.path.join(folder, fname)
    if not image_index:
        raise FileNotFoundError("No images found under " + data_root)
    df["filepath"] = df["image_id"].map(image_index)
    missing = int(df["filepath"].isna().sum())
    if missing:
        print("[load_metadata] WARNING: dropping", missing, "rows with no image file.")
        df = df.dropna(subset=["filepath"]).reset_index(drop=True)
    df["lesion_id"] = df["lesion_id"].fillna(
        pd.Series(["unknown_" + str(i) for i in range(len(df))], index=df.index))
    return df


def make_splits(df, val_frac=0.15, test_frac=0.15, seed=42):
    # Split by lesion_id so the same lesion never leaks across splits.
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    tv_idx, test_idx = next(gss.split(df, groups=df["lesion_id"]))
    df_tv = df.iloc[tv_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)
    val_rel = val_frac / (1.0 - test_frac)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_rel, random_state=seed)
    tr_idx, val_idx = next(gss2.split(df_tv, groups=df_tv["lesion_id"]))
    df_train = df_tv.iloc[tr_idx].reset_index(drop=True)
    df_val = df_tv.iloc[val_idx].reset_index(drop=True)
    for a, b in [(df_train, df_val), (df_train, df_test), (df_val, df_test)]:
        assert not (set(a["lesion_id"]) & set(b["lesion_id"])), "lesion leak!"
    return {"train": df_train, "val": df_val, "test": df_test}


def compute_class_weights(labels):
    counts = Counter(int(x) for x in labels)
    n_total = sum(counts.values())
    return torch.tensor([n_total / (2 * counts.get(c, 1)) for c in (BENIGN, MALIGNANT)],
                        dtype=torch.float32)


def make_weighted_sampler(labels):
    counts = Counter(int(x) for x in labels)
    cw = {c: 1.0 / counts[c] for c in counts}
    sw = [cw[int(x)] for x in labels]
    return WeightedRandomSampler(torch.tensor(sw, dtype=torch.double), len(sw), replacement=True)


def build_transforms(train):
    base = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if train:
        base += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                 transforms.RandomRotation(20),
                 transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)]
    base += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(base)


class HAM10000Dataset(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        return self.transform(img), torch.tensor(int(row["label"]), dtype=torch.long)


def build_ham10000_dataloaders(data_root=DEFAULT_DATA_ROOT, image_subdirs=DEFAULT_IMAGE_SUBDIRS,
                               batch_size=32, num_workers=2, val_frac=0.15, test_frac=0.15,
                               seed=42, use_weighted_sampler=True):
    df = load_metadata(data_root, image_subdirs)
    splits = make_splits(df, val_frac, test_frac, seed)
    class_weights = compute_class_weights(splits["train"]["label"])
    ds = {"train": HAM10000Dataset(splits["train"], build_transforms(True)),
          "val": HAM10000Dataset(splits["val"], build_transforms(False)),
          "test": HAM10000Dataset(splits["test"], build_transforms(False))}
    sampler = make_weighted_sampler(splits["train"]["label"]) if use_weighted_sampler else None
    loaders = {
        "train": DataLoader(ds["train"], batch_size=batch_size, sampler=sampler,
                            shuffle=(sampler is None), num_workers=num_workers,
                            pin_memory=True, drop_last=True),
        "val": DataLoader(ds["val"], batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True),
        "test": DataLoader(ds["test"], batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True)}

    def counts(labels):
        c = Counter(int(x) for x in labels)
        return {"benign": c.get(BENIGN, 0), "malignant": c.get(MALIGNANT, 0)}

    info = {"n_total": len(df),
            "split_sizes": {k: len(v) for k, v in splits.items()},
            "class_counts": {k: counts(v["label"]) for k, v in splits.items()},
            "class_weights": class_weights.tolist(),
            "dx_breakdown": dict(Counter(df["dx"]))}
    return loaders, info
