# Skin Lesion Classifier — Bias Audit Across Skin Tones

A benign-vs-malignant skin-lesion classifier trained on **HAM10000**, then audited for
**performance bias across skin tones** using **Fitzpatrick 17k**, with a rebalancing
mitigation. Built end-to-end in PyTorch on a single free Colab GPU.

> **The headline isn't the classifier — it's the audit.** The most important result of
> this project is a *methodological* one: a naïve cross-dataset bias test produced a
> completely misleading answer, and only careful experimental design revealed the truth.

---

## TL;DR results

| Stage | Result |
|-------|--------|
| Classifier (HAM10000 test set) | **85% accuracy**, 0.78 malignant sensitivity, 0.87 specificity |
| Naïve bias test (HAM model → Fitzpatrick) | Model collapsed to **0.22 sensitivity on every skin tone** — a *domain-shift confound*, not bias |
| Clean bias test (fine-tuned on Fitzpatrick) | **No disadvantage for darker skin** (sensitivity: light 0.67, medium 0.78, dark 0.71) |
| Mitigation (skin-tone rebalancing) | Improved **all** groups; dark skin most: **0.71 → 0.88** |

**Finding:** after controlling for domain shift, this model showed **no bias against
darker skin** — the bigger real risk was a silent failure mode (wrong image modality)
that degraded performance for *everyone*. Skin-tone rebalancing then improved cancer
detection across all groups simultaneously.

---

## Why this is more than a tutorial project

Training a CNN on HAM10000 is one of the most-done beginner projects in computer vision.
What this repo adds:

1. **It catches a confound that fakes the result.** Running the HAM10000-trained model
   directly on Fitzpatrick gives ~0.22 sensitivity across the board, because HAM10000 is
   *dermatoscopic* (contact-lens close-ups) while Fitzpatrick is *clinical* photos. A
   less careful analysis would have reported "no bias" from a model that was simply
   broken — a textbook **domain-shift** trap.

2. **It re-runs the experiment correctly.** Fine-tuning on Fitzpatrick removes the
   confound, giving an honest per-skin-tone comparison on a held-out test set.

3. **It reports an honest negative result.** The hypothesized "fails on dark skin"
   pattern did not appear. Reporting that — instead of forcing a positive — is the point
   of a real audit.

4. **It states its own limitations.** The darkest-skin test group is small (42 malignant
   cases), so group differences are likely within noise. The defensible claim is narrow
   and explicit.

---

## Methodology highlights

- **Leakage-free splits:** HAM10000 contains multiple images per physical lesion; splits
  are grouped by `lesion_id` so no lesion appears in both train and test
  (`GroupShuffleSplit`).
- **Imbalance handling:** inverse-frequency class weighting + an optional
  `WeightedRandomSampler`; evaluation never resampled, so reported metrics are honest.
- **Metric choice:** the headline metric is **malignant sensitivity** (recall on cancer),
  not accuracy — on an imbalanced screening task a "predict benign" model scores high
  accuracy while being clinically useless and maximally dangerous.
- **Transfer learning:** ResNet50 (ImageNet) with a fresh 2-class head; head-only training
  first, then full fine-tuning (65% → 85% accuracy).
- **Fairness mitigation:** oversample under-represented skin-tone groups during training,
  then re-measure per-group sensitivity.

---

## Repo structure

| File | Purpose |
|------|---------|
| `data_loader.py` | HAM10000 loading, 7→2 label mapping, leakage-free splits, imbalance handling, PyTorch `Dataset`/`DataLoader`. |
| `train.py` | Transfer-learning training loop; metrics report malignant sensitivity; saves best by balanced accuracy. |
| `bias_eval.py` | Runs a trained model on Fitzpatrick 17k and reports performance per skin-tone group. |
| `fitz_train.py` | Fine-tunes on Fitzpatrick (removes domain shift) and measures the bias gap, with an optional tone-rebalancing mitigation. |
| `requirements.txt` | Dependencies. |

---

## How to run (Google Colab)

```python
from google.colab import drive
drive.mount('/content/drive')
# data expected under /content/drive/MyDrive/medical-bias/

import train
model = train.run(epochs=6, batch_size=64, lr=1e-4, freeze_backbone=False)  # ~85% acc

import fitz_train
_, baseline = fitz_train.run(epochs=6, balance_by_tone=False)  # clean bias measurement
_, fixed    = fitz_train.run(epochs=6, balance_by_tone=True)   # rebalancing mitigation
```

---

## Datasets

- **HAM10000** — Tschandl et al., *Scientific Data* 2018 (Kaggle: "Skin Cancer MNIST: HAM10000").
- **Fitzpatrick 17k** — Groh et al., *CVPR Workshops* 2021 (skin-tone-labeled clinical images).

---

## Limitations & honest caveats

- Darkest-skin test group is small (n≈83, 42 cancers) → per-group metrics are noisy and
  group gaps are likely not statistically significant.
- Single model architecture and single random seed; no significance testing or
  confidence intervals (next step).
- Fitzpatrick images are background-removed clinical photos; results may not transfer to
  other clinical settings.

> ⚠️ Research and educational use only. Not a medical device; not for clinical diagnosis.
