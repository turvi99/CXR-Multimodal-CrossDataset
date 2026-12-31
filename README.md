# ClinFuse-CXR: Lightweight Multimodal Chest X-Ray Diagnosis with Cross-Dataset Generalization

A reproducible PyTorch implementation for **multi-label chest X-ray (CXR) diagnosis** combining radiographic images and clinical report text via a parameter-efficient dual-encoder architecture with bidirectional cross-modal attention fusion, evaluated with **leakage-free patient-level splitting**, **1,000-sample bootstrap 95% confidence intervals**, and **zero-shot cross-dataset testing on NIH ChestX-ray14**.

---

## Key Highlights

- **Parameter-efficient multimodal design:** `MobileNetV3-Small` (last 3 convolutional blocks + projection trainable) paired with `emilyalsentzer/Bio_ClinicalBERT` (last 2 transformer layers + projection trainable) — **109,593,547 total parameters / 15,176,651 trainable parameters (13.8%)**, verified directly via PyTorch.
- **Leakage-free evaluation:** Patient-level (`subject_id`) splitting via `GroupShuffleSplit` (or 5-fold `GroupKFold` via `--folds 5`) with an assertion verifying zero patient overlap between train and validation sets.
- **Per-study report alignment & NegEx-style labeling:** Matches each radiograph strictly to its own study report (verified exact `len(unique_studies) == len(texts)` across 64,586/64,586 train and 500/500 validation patient rows) and extracts binary labels using clause-level negation scoping.
- **True zero-shot cross-dataset evaluation:** Evaluates directly on **8,000 NIH ChestX-ray14 images across 5,628 patients** sampled from all 12 shards of the official Kaggle archive (`--chestxray14-zip`, no 45 GB full extraction needed).
- **Masked multi-label training & evaluation:** Cleanly handles missing/unannotated labels (e.g., `Fracture` in NIH ChestX-ray14, masked as `-1`) and uncertain labels (`--uncertainty ones|zeros|ignore`).
- **Built-in reproducibility & resume:** Fixed seeds, rolling per-epoch resume checkpoints (`--resume`), exact JSON logging of config, per-module parameter counts, class counts (`pos`/`neg`/`ignored`), and 1,000-sample bootstrap 95% CIs.

---

## Architecture & Exact Parameter Breakdown

```text
  Chest X-Ray (224×224 RGB)                  Clinical Report (≤64 WordPiece tokens)
             │                                                │
             ▼                                                ▼
   MobileNetV3-Small (last 3 blocks)       Bio_ClinicalBERT (last 2 layers, [CLS])
     Linear(576→128)+LN+ReLU                  Linear(768→128)+LN+ReLU
             │                                                │
             └──────────────► Bidirectional Multi-Head ◄──────┘
                              Cross-Modal Attention (4 heads, d=128)
                              Residual + LayerNorm → concat [v'; t'] (256-d)
                                      │                    │
                     ┌────────────────┘                    └──────────────────┐
                     ▼                                                        ▼
      Dataset-Conditioned Head                                     Domain Adversary (DANN)
   Linear(256→128)+ReLU+Dropout(0.3)                           Gradient Reversal Layer (GRL)
     + Linear(128→10) + Emb(3,10)                              Linear(256→64)+ReLU+Drop→3
                     │                                                        │
                     ▼                                                        ▼
       10 Harmonized Pathology Logits                            Domain Prediction (inactive
                                                               when only 1 train domain exists)
```

Measured directly from PyTorch (`python clinfuse_cxr.py --mode check`):

| Component | Total Parameters | Trainable Parameters |
| :--- | ---: | ---: |
| `img_enc` (`MobileNetV3-Small` + projector) | 1,001,120 | 718,752 |
| `txt_enc` (`Bio_ClinicalBERT` + projector) | 108,408,960 | 14,274,432 |
| `fusion` (Bidirectional Cross-Modal Attention, 4 heads) | 132,608 | 132,608 |
| `domain_h` (DANN GRL Domain Classifier) | 16,643 | 16,643 |
| `clf` (Dataset-Conditioned Head, 10 classes) | 34,216 | 34,216 |
| **Total** | **109,593,547** | **15,176,651** |

---

## Verified Experimental Results

All metrics below are copied directly from [`clinfuse_outputs/results_cross_attn.json`](clinfuse_outputs/results_cross_attn.json).

### Run Configuration
- **Variant:** `cross_attn` (bidirectional multi-head attention, `head=conditioned`, `fusion=mha`, `d=128`, `max_text_len=64`, `dropout=0.3`)
- **Split:** Single patient-level `GroupShuffleSplit` (`seed=42`) — **6,655 train images (1,803 patients)**, **1,173 in-domain val images (319 patients)**, **0 overlapping patients**
- **Optimization:** `AdamW` (`lr=1e-4`, `weight_decay=1e-2`), `CosineAnnealingWarmRestarts`, `batch_size=4`, balanced masked `BCEWithLogitsLoss`, gradient clipping (`1.0`), `epochs=10`, early stopping (`patience=3`) → **stopped at Epoch 6, best checkpoint at Epoch 3**
- **Hardware:** CPU-only (8 threads)
- **Domain Adaptation Note:** Only one training domain (`MIMIC`, `domain_id=0`) was present in this run, so **DANN (`lambda_domain=0.1`) and MAML (`lambda_meta=0.05`) were automatically disabled** (`dann_active: false`, `maml_active: false`).
- **Bootstrap:** `n = 1,000` resamples for 95% confidence intervals

### Aggregate Summary (Best Checkpoint: Epoch 3)

| Evaluation Set | Images | Patients | Classes | Mean AUC-ROC | 95% Bootstrap CI | Loss | Label Source |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| **MIMIC-CXR `p10` (in-domain val)** | 1,173 | 319 | 10 | **0.9246** | [0.9145, 0.9344] | 0.6218 | Clause-level NegEx rules |
| **MIMIC-CXR `p10` (held-out val)**\* | 75 | 16 | 10 | **0.9562** | [0.9232, 0.9753] | 0.4818 | Clause-level NegEx rules |
| **NIH ChestX-ray14 (zero-shot cross-test)**† | 8,000 | 5,628 | 9 | **0.6607** | [0.6503, 0.6711] | 1.4959 | `Data_Entry_2017.csv` |

\* *Small held-out subset: `Pneumothorax` (`pos=1`, `neg=74`) and `Fracture` (`pos=1`, `neg=74`) each have a single positive example, so their `1.0000` AUC reflects tiny sample size rather than generalization.*  
† *NIH ChestX-ray14 has no free-text radiology reports (placeholder text `"Chest radiograph frontal view."` is supplied at test time) and does not annotate `Fracture` (masked as `-1` across all 8,000 images). `Infiltration` is mapped to `Lung Opacity`.*

### Per-Class AUC-ROC & Sample Counts

| Pathology | MIMIC In-Domain Val (`n=1,173`) | 95% CI | Pos / Neg | NIH ChestX-ray14 (`n=8,000`) | 95% CI | Pos / Neg |
| :--- | ---: | :---: | :---: | ---: | :---: | :---: |
| Atelectasis | 0.8969 | [0.8726, 0.9203] | 303 / 870 | 0.7013 | [0.6844, 0.7182] | 823 / 7,177 |
| Cardiomegaly | 0.8965 | [0.8683, 0.9229] | 145 / 1,028 | 0.7345 | [0.6996, 0.7673] | 192 / 7,808 |
| Consolidation | 0.9541 | [0.9224, 0.9760] | 71 / 1,102 | 0.6249 | [0.5918, 0.6592] | 297 / 7,703 |
| Edema | 0.9653 | [0.9520, 0.9780] | 190 / 983 | **0.8106** | [0.7863, 0.8355] | 169 / 7,831 |
| Effusion | 0.9444 | [0.9296, 0.9579] | 291 / 882 | 0.7585 | [0.7436, 0.7750] | 976 / 7,024 |
| No Finding | 0.9744 | [0.9662, 0.9821] | 305 / 868 | 0.6967 | [0.6855, 0.7076] | 4,337 / 3,663 |
| Pneumonia | 0.9687 | [0.9517, 0.9829] | 115 / 1,058 | 0.4656 | [0.4059, 0.5252] | 106 / 7,894 |
| Pneumothorax | **0.9941** | [0.9867, 0.9983] | 67 / 1,106 | 0.5547 | [0.5245, 0.5829] | 363 / 7,637 |
| Lung Opacity | 0.9120 | [0.8906, 0.9324] | 270 / 903 | 0.5999 | [0.5818, 0.6166] | 1,451 / 6,549 |
| Fracture | 0.7398 | [0.6644, 0.8147] | 56 / 1,117 | *N/A (masked)* | — | 0 / 0 (8,000 ignored) |
| **Mean AUC** | **0.9246** | **[0.9145, 0.9344]** | *(10 classes)* | **0.6607** | **[0.6503, 0.6711]** | *(9 classes)* |

Held-out MIMIC-CXR `p10` val (`n=75`, `16` patients) per-class AUCs: Atelectasis `0.9239` (14/61), Cardiomegaly `0.9379` (14/61), Consolidation `0.9028` (3/72), Edema `0.9727` (20/55), Effusion `0.9616` (37/38), No Finding `0.9960` (12/63), Pneumonia `0.9486` (5/70), Pneumothorax `1.0000` (1/74), Lung Opacity `0.9189` (17/58), Fracture `1.0000` (1/74).

### Per-Class Comparison Plot

![Per-Class AUC-ROC: MIMIC-CXR p10 vs. NIH ChestX-ray14](assets/per_class_auc.png)

### Training Dynamics

![Training Loss and Validation Mean AUC across Epochs 1–6](assets/training_curve.png)

*Note: Training was briefly interrupted during Epoch 3 prior to adding rolling resume state. Epochs 1–2 (`ValAUC = 0.9032, 0.9211`) were recorded in the initial run log; Epochs 3–6 (`0.9246, 0.9171, 0.9158, 0.9146`) are stored directly in `clinfuse_outputs/results_cross_attn.json`.*

---

## Repository Structure

```text
CXR-Multimodal-CrossDataset/
├── clinfuse_cxr.py                         # Full pipeline: check, preprocess, train, ablate, CV, bootstrap
├── requirements.txt                        # Python dependencies
├── README.md                               # Verified documentation & results
├── .gitignore                              # Excludes datasets, caches, CSVs, and model weights
├── assets/
│   ├── per_class_auc.png                   # Per-class AUC bar chart with 95% bootstrap CIs
│   └── training_curve.png                  # Loss & validation AUC curves (Epochs 1–6)
└── clinfuse_outputs/
    └── results_cross_attn.json             # Exact verified evaluation output & config
```

*(Raw datasets, preprocessed `manifest_*.csv` files, `image_cache/`, and `.pth` checkpoints are intentionally excluded via `.gitignore` to comply with PhysioNet / MIMIC-CXR data-use terms and GitHub file-size limits.)*

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data
- **MIMIC-CXR:** Place your credentialed images under `official_data_iccv_final/` and CSVs (`mimic_cxr_aug_train.csv`, `mimic_cxr_aug_validate.csv`) in the repo root. Optionally pass official PhysioNet labels via `--mimic-chexpert-csv <path/to/mimic-cxr-2.0.0-chexpert.csv>`.
- **NIH ChestX-ray14:** Either extract into `chexpert/chestxray14/` or pass the Kaggle zip archive directly via `--chestxray14-zip <path/to/archive.zip>` (samples `224×224` PNGs directly from the zip without unpacking ~45 GB).
- **CheXpert (optional):** Extract Stanford AIMI `valid.csv` and `valid/` into `chexpert/`.

### 3. Run Pipeline
```bash
# Verify environment, paths, and exact parameter breakdown
python clinfuse_cxr.py --mode check --chestxray14-zip path/to/nih_chestxray14.zip

# Preprocess datasets into clinfuse_outputs/
python clinfuse_cxr.py --mode preprocess --chestxray14-zip path/to/nih_chestxray14.zip --max-samples 8000

# Train & evaluate (single patient-level split; GPU defaults: bs=32, lr=3e-4)
python clinfuse_cxr.py --mode train --variant cross_attn --bootstrap 1000

# Reproduce the CPU-friendly run reported above
python clinfuse_cxr.py --mode train --variant cross_attn --batch-size 4 --lr 1e-4 --bootstrap 1000

# Resume an interrupted run from rolling per-epoch checkpoint
python clinfuse_cxr.py --mode train --variant cross_attn --batch-size 4 --lr 1e-4 --resume

# Additional modes implemented (best run on GPU)
python clinfuse_cxr.py --mode train --variant cross_attn --folds 5 --bootstrap 1000
python clinfuse_cxr.py --mode ablate --bootstrap 1000
```

CLI flags also include `--head {conditioned,linear}`, `--fusion {mha,ffn_concat}`, `--text-section {impression_first,full}`, `--uncertainty {ones,zeros,ignore}`, `--epochs`, `--patience`, `--weight-decay`, `--lambda-domain`, `--lambda-meta`, and `--seed`.

---

## Known Limitations & Scope

1. **Subset & label source:** In-domain training/validation uses the **MIMIC-CXR `p10` subset** (7,828 train / 75 held-out images) with rule-based NegEx labels rather than the full 227,835-study MIMIC-CXR dataset or official CheXpert labeller.
2. **In-domain label-text coupling:** MIMIC-CXR labels are derived from the same study's radiology report fed to the text encoder, which can inflate in-domain AUC. The zero-shot NIH ChestX-ray14 evaluation (`0.6607` mean AUC) is completely independent of MIMIC reports and provides an unbiased cross-institutional test.
3. **Cross-dataset modality gap:** NIH ChestX-ray14 contains images only (no reports), so placeholder text is passed to the text encoder during zero-shot testing. Findings such as `Edema` (`0.8106`), `Effusion` (`0.7585`), and `Cardiomegaly` (`0.7345`) transfer substantially better than `Pneumonia` (`0.4656`) and `Pneumothorax` (`0.5547`).
4. **Domain adaptation & ablations:** DANN and MAML are implemented and guarded to activate only when `≥2` training domains are loaded; they were disabled in this single-domain run. Running 5-fold patient-level CV (`--folds 5`) and the 4-variant ablation study (`--mode ablate`) on GPU is planned future work.

---

## Revision History

The initial repository snapshot (`d8cf431`) contained legacy scripts and slide artifacts that suffered from image-level train/validation leakage, a hardcoded `"CheXpert"` evaluation label applied to MIMIC-CXR validation data, patient-level report concatenation, and prefix-only negation errors. Those obsolete files were removed and replaced with `clinfuse_cxr.py`, verified NIH ChestX-ray14 evaluation, patient-level splitting, clause-level NegEx labeling, exact parameter logging, bootstrap 95% confidence intervals, and regenerated plots from verified outputs.

---

## References

- Johnson, A. E. W., et al. (2019). *MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports.* Scientific Data, 6(1), 317.
- Wang, X., et al. (2017). *ChestX-ray8: Hospital-scale chest X-ray database and benchmarks.* CVPR.
- Alsentzer, E., et al. (2019). *Publicly available clinical BERT embeddings.* Clinical NLP Workshop at NAACL.
- Howard, A., et al. (2019). *Searching for MobileNetV3.* ICCV.
- Ganin, Y., et al. (2016). *Domain-adversarial training of neural networks.* JMLR, 17(1), 2096–2030.
