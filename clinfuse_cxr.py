"""
ClinFuse-CXR (v2) — Clean, Reproducible Multimodal Chest X-Ray Pipeline
=======================================================================

Key fixes & upgrades over the original `cxr_cross_dataset_cpu_optimized.py`:
  1. Honest dataset separation: `mimic_val` is labeled "MIMIC (held-out val)",
     never hardcoded as "CheXpert". Real CheXpert and NIH ChestX-ray14 loaders
     are cleanly separated with flexible path resolution (including nested
     ChestX-ray14 `images_*/images/` subfolders).
  2. Leakage-free patient-level splitting (`subject_id`) via GroupShuffleSplit
     or 5-fold GroupKFold cross-validation (`--folds 5`).
  3. Consistent 10-class harmonized label tracking (never silently omits
     `Effusion`), with per-class sample/positive/negative counts and automatic
     handling of missing labels (e.g. `Fracture` in NIH ChestX-ray14).
  4. Optional official `mimic-cxr-2.0.0-chexpert.csv` label merge; otherwise
     uses rule-based NLP extraction and records `"label_source"` explicitly.
  5. Uncertainty handling for CheXpert (`--uncertainty ones|zeros|ignore`).
  6. Paper-matched defaults (all CLI-overridable): MobileNetV3-Small (last 3
     blocks trainable), Bio_ClinicalBERT (last 2 transformer layers trainable),
     d=128, max_len=64, dropout=0.3, 224x224, rotation ±10°, jitter ±0.2,
     batch_size=32, lr=3e-4, weight_decay=1e-2, CosineAnnealingWarmRestarts,
     epochs=10, patience=3, lambda_domain=0.1, lambda_meta=0.05.
  7. Real ablation modes (`--variant image_only|text_only|concat|cross_attn`),
     1,000-sample bootstrap 95% CIs (`--bootstrap 1000`), exact per-module
     parameter count logging, and clear DANN/MAML activation guards when only
     one training domain is present.
  8. Auto-detects CUDA GPU or CPU (8 threads) and writes all outputs to
     `clinfuse_outputs/` so original snapshot files are never overwritten.

Usage examples:
  # 1. Inspect available data on disk, package status, and parameter counts:
  python clinfuse_cxr.py --mode check

  # 2. Preprocess all available datasets:
  python clinfuse_cxr.py --mode preprocess

  # 3. Single split train + eval (auto-uses GPU if available):
  python clinfuse_cxr.py --mode train --variant cross_attn

  # 4. 5-fold patient-level CV with 1000-sample bootstrap CIs:
  python clinfuse_cxr.py --mode train --variant cross_attn --folds 5 --bootstrap 1000

  # 5. Run all 4 ablations (image_only, text_only, concat, cross_attn):
  python clinfuse_cxr.py --mode ablate --bootstrap 1000
"""

from __future__ import annotations

import argparse
import ast
import gc
import io
import json
import os
import random
import re
import time
import warnings
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")

# =============================================================================
# HARMONIZED LABELS (10 classes)
# =============================================================================

HARMONIZED_LABELS: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "No Finding",
    "Pneumonia",
    "Pneumothorax",
    "Lung Opacity",
    "Fracture",
]

LABEL_MAPS: Dict[str, Dict[str, str]] = {
    "mimic": {
        "Atelectasis": "Atelectasis",
        "Cardiomegaly": "Cardiomegaly",
        "Consolidation": "Consolidation",
        "Edema": "Edema",
        "Pleural Effusion": "Effusion",
        "No Finding": "No Finding",
        "Pneumonia": "Pneumonia",
        "Pneumothorax": "Pneumothorax",
        "Lung Opacity": "Lung Opacity",
        "Fracture": "Fracture",
    },
    "chexpert": {
        "Atelectasis": "Atelectasis",
        "Cardiomegaly": "Cardiomegaly",
        "Consolidation": "Consolidation",
        "Edema": "Edema",
        "Pleural Effusion": "Effusion",
        "No Finding": "No Finding",
        "Pneumonia": "Pneumonia",
        "Pneumothorax": "Pneumothorax",
        "Lung Opacity": "Lung Opacity",
        "Fracture": "Fracture",
    },
    "chestxray14": {
        "Atelectasis": "Atelectasis",
        "Cardiomegaly": "Cardiomegaly",
        "Consolidation": "Consolidation",
        "Edema": "Edema",
        "Effusion": "Effusion",
        "No Finding": "No Finding",
        "Pneumonia": "Pneumonia",
        "Pneumothorax": "Pneumothorax",
        "Infiltration": "Lung Opacity",
        # Note: NIH ChestX-ray14 does NOT annotate Fracture.
    },
}

DEFAULT_PATHS = {
    "workspace_dir": str(Path(__file__).resolve().parent),
    "mimic_images_dir": "official_data_iccv_final",
    "mimic_train_csv": "mimic_cxr_aug_train.csv",
    "mimic_val_csv": "mimic_cxr_aug_validate.csv",
    "mimic_chexpert_csv": "",  # Optional official PhysioNet mimic-cxr-2.0.0-chexpert.csv
    "chexpert_dir": "chexpert",
    "chexpert_csv": "",  # Auto-detected inside chexpert_dir (valid.csv / train.csv)
    "chestxray14_dir": "chexpert/chestxray14",
    "chestxray14_csv": "",  # Auto-detected Data_Entry_2017.csv inside chestxray14_dir
    "chestxray14_zip": "",  # Optional Kaggle NIH ChestX-ray14 archive (.zip) — avoids 45 GB extract
    "output_dir": "clinfuse_outputs",
}

# =============================================================================
# REPRODUCIBILITY & DEVICE
# =============================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str = "auto", cpu_threads: int = 8):
    import torch

    if requested == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested)

    if device.type == "cpu":
        torch.set_num_threads(cpu_threads)
        os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
        os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
    return device


# =============================================================================
# TEXT PARSING & NLP LABEL EXTRACTION (FALLBACK WHEN OFFICIAL LABELS ABSENT)
# =============================================================================

_LABEL_KEYWORDS: Dict[str, List[str]] = {
    "Atelectasis": [r"\batelectasis\b", r"\batelectatic\b"],
    "Cardiomegaly": [
        r"\bcardiomegaly\b",
        r"\benlarged cardiac\b",
        r"\benlarged heart\b",
        r"\bcardiac enlargement\b",
        r"\bheart (?:size )?is (?:mildly |moderately |markedly )?enlarged\b",
    ],
    "Consolidation": [r"\bconsolidation\b", r"\bconsolidative\b"],
    "Edema": [
        r"\bedema\b",
        r"\bpulmonary edema\b",
        r"\bvascular congestion\b",
        r"\bfluid overload\b",
    ],
    "Effusion": [r"\beffusion(?:s)?\b", r"\bpleural fluid\b"],
    "No Finding": [
        r"\bno acute cardiopulmonary\b",
        r"\bno acute intrathoracic\b",
        r"\bno acute process\b",
        r"\bno acute finding(?:s)?\b",
        r"\bnormal (?:study|chest|radiograph|lungs)\b",
        r"\bunremarkable\b",
        r"\bno active disease\b",
        r"\bclear lungs\b",
        r"\blungs are clear\b",
    ],
    "Pneumonia": [r"\bpneumonia\b"],
    "Pneumothorax": [r"\bpneumothorax\b"],
    "Lung Opacity": [
        r"\bopacit(?:y|ies)\b",
        r"\binfiltrat(?:e|es|ed|ion)\b",
        r"\bhaziness\b",
        r"\bhaze\b",
    ],
    "Fracture": [r"\bfracture(?:s)?\b"],
}

# Pre-negation triggers: negate all findings in the remainder of the clause
# (including comma/and/or lists like "no consolidation, effusion or pneumothorax")
# until a clause-terminating conjunction ("but", "however", "although", "except", etc.).
_PRE_NEGATION_RE = re.compile(
    r"\b(?:"
    r"no evidence (?:of|for)|"
    r"no (?:definite|definitive|convincing|significant|acute|focal|new|obvious|large|overt|discrete|gross|superimposed|interval|persisting|persistent|residual|radiographic|obvious)\s+|"
    r"no\s+(?=[a-z])|"
    r"without\s+(?:evidence of\s+)?|"
    r"negative for\s+|"
    r"absence of\s+|"
    r"free of\s+|"
    r"clear of\s+|"
    r"denies\s+|"
    r"rather than\s+|"
    r"rule out\s+|"
    r"r/o\s+|"
    r"no longer\s+|"
    r"resolved\s+|"
    r"not\s+(?:evidence of\s+)?|"
    r"unlikely\s+(?:to represent\s+|to be\s+)?"
    r")",
    flags=re.IGNORECASE,
)

# Clause terminators that end a pre-negation scope (so "no effusion, but edema" keeps edema positive).
_SCOPE_TERM_RE = re.compile(
    r"\b(?:but|however|although|though|except|aside from|apart from|whereas|while|otherwise|nevertheless|nonetheless|which|with persistent|with residual|with mild|with moderate|with severe|with small|with large)\b",
    flags=re.IGNORECASE,
)

# Post-negation / strong uncertainty triggers within the same sentence right after a finding.
_POST_NEGATION_RE = re.compile(
    r"^\s*(?:is|are|was|were|be|been|being|appears?|may)?\s*"
    r"(?:not\s+(?:seen|identified|demonstrated|present|detected|evident|apparent|excluded|ruled out)|"
    r"no longer\s+(?:seen|present|identified|evident)|"
    r"(?:has|have)\s+resolved|"
    r"absent|resolved|excluded|unlikely|"
    r"cannot be\s+(?:excluded|ruled out)|"
    r"not\s+excluded)",
    flags=re.IGNORECASE,
)

# Also treat "questionable X" / "cannot exclude X" / "possible X" immediately before X as negated (conservative).
_UNCERTAIN_PRE_RE = re.compile(
    r"\b(?:cannot exclude|can not exclude|could not exclude|unlikely|less likely|questionable|equivocal)\b",
    flags=re.IGNORECASE,
)


def _parse_list_field(value) -> List[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, (list, tuple)):
            return [str(v) for v in parsed]
        return [str(parsed)]
    except Exception:
        return [str(value)]


def extract_impression_or_full(report_text: str, mode: str = "impression_first") -> str:
    """
    Extract Impression section when available and non-empty (falling back to
    full text so blank `Impression:` headers do not destroy clinical signal).
    """
    if not report_text or not isinstance(report_text, str):
        return "Chest radiograph. No report available."
    cleaned = re.sub(r"\s+", " ", report_text).strip()
    if not cleaned:
        return "Chest radiograph. No report available."
    if mode == "full":
        return cleaned

    matches = re.findall(r"impression\s*:\s*(.*?)(?=findings\s*:|indication\s*:|comparison\s*:|impression\s*:|$)",
                         cleaned, flags=re.IGNORECASE)
    non_empty = [m.strip(" .;-") for m in matches if len(m.strip(" .;-")) >= 10]
    if non_empty:
        return " ".join(non_empty)
    return cleaned


def _extract_study_id(image_rel: str) -> Optional[str]:
    """Parse MIMIC study_id (e.g. '50414267') from path '.../s50414267/...'."""
    m = re.search(r"/s(\d+)/", image_rel.replace("\\", "/"))
    return m.group(1) if m else None


def _split_clauses(text_lower: str) -> List[str]:
    """Split report text into sentence/section clauses for accurate negation scoping."""
    cleaned = re.sub(r"\b(?:findings|impression|indication|comparison|history)\s*:", ". ", text_lower)
    return [c.strip() for c in re.split(r"[.!?\n;]+", cleaned) if c.strip()]


def _negated_spans_in_clause(clause: str) -> List[Tuple[int, int]]:
    """Return character spans covered by pre-negation or strong uncertainty triggers."""
    spans: List[Tuple[int, int]] = []
    for regex in (_PRE_NEGATION_RE, _UNCERTAIN_PRE_RE):
        for m in regex.finditer(clause):
            start = m.start()
            # Scope runs until the next clause terminator or end of sentence clause.
            term = _SCOPE_TERM_RE.search(clause, pos=m.end())
            end = term.start() if term else len(clause)
            spans.append((start, end))
    return spans


def _in_negated_span(pos: int, spans: List[Tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in spans)


def _is_post_negated(clause: str, end_pos: int) -> bool:
    # Examine the remainder of this sub-clause (up to next comma or clause break).
    tail = clause[end_pos:end_pos + 80]
    comma = re.search(r"[,;]", tail)
    sub_tail = tail[:comma.start()] if comma else tail
    if _POST_NEGATION_RE.search(tail):
        return True
    if re.search(r"\b(?:cannot be (?:excluded|ruled out)|not excluded|not ruled out)\b", sub_tail):
        return True
    return False


def extract_labels_from_text(report_text: str) -> Dict[str, int]:
    """
    Extract binary pathology labels using NegEx-style clause-level negation
    scoping (handles lists such as "no consolidation, effusion or pneumothorax",
    post-negations such as "no pneumothorax is seen" / "not excluded", and
    avoids substring false positives).
    """
    labels = {lbl: 0 for lbl in HARMONIZED_LABELS}
    if not report_text or not isinstance(report_text, str):
        return labels

    text_lower = report_text.lower()
    clauses = _split_clauses(text_lower)

    # Check "No Finding" phrases directly across full text first
    explicit_no_finding = False
    for pat in _LABEL_KEYWORDS["No Finding"]:
        if re.search(pat, text_lower):
            explicit_no_finding = True
            break

    for clause in clauses:
        neg_spans = _negated_spans_in_clause(clause)
        for lbl, patterns in _LABEL_KEYWORDS.items():
            if lbl == "No Finding" or labels[lbl] == 1:
                continue
            for pat in patterns:
                for m in re.finditer(pat, clause):
                    if _in_negated_span(m.start(), neg_spans):
                        continue
                    if _is_post_negated(clause, m.end()):
                        continue
                    # Special guard: "normal" / "clear" / "unremarkable" is handled via No Finding only
                    labels[lbl] = 1
                    break
                if labels[lbl] == 1:
                    break

    pathology_found = any(labels[l] == 1 for l in HARMONIZED_LABELS if l != "No Finding")
    if pathology_found:
        labels["No Finding"] = 0
    elif explicit_no_finding or any(
        p in text_lower for p in ("normal", "no acute", "unremarkable", "clear lungs", "lungs are clear")
    ):
        labels["No Finding"] = 1
    return labels


def _print_label_distribution(df: pd.DataFrame, title: str) -> None:
    print(f"\n  [{title}] {len(df):,} images | {df['subject_id'].nunique():,} patients")
    print(f"    {'Label':<18} {'Pos':>7} {'Neg':>7} {'Ign':>6} {'Rate':>7}")
    print(f"    {'-' * 49}")
    for lbl in HARMONIZED_LABELS:
        vals = df[lbl].to_numpy(dtype=float)
        pos = int((vals == 1).sum())
        neg = int((vals == 0).sum())
        ign = int((vals < 0).sum() + np.isnan(vals).sum())
        valid = pos + neg
        rate = (100.0 * pos / valid) if valid > 0 else 0.0
        print(f"    {lbl:<18} {pos:>7} {neg:>7} {ign:>6} {rate:>6.1f}%")


def _map_uncertainty(series: pd.Series, policy: str) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if policy == "ones":
        return s.fillna(0).replace(-1, 1).astype(int)
    if policy == "zeros":
        return s.fillna(0).replace(-1, 0).astype(int)
    if policy == "ignore":
        return s.fillna(0).astype(int)  # Keeps -1 as ignore mask
    raise ValueError(f"Unknown uncertainty policy: {policy}")


# =============================================================================
# PREPROCESSING
# =============================================================================

def _resize_to_png(src: Path, dst: Path, size: Tuple[int, int]) -> bool:
    if dst.exists():
        return True
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        img = Image.open(str(src)).convert("L").resize(size, Image.LANCZOS)
        img.save(str(dst), format="PNG", optimize=True)
        return True
    except Exception:
        return False


def _load_mimic_official_labels(csv_path: str, policy: str) -> Optional[pd.DataFrame]:
    if not csv_path or not Path(csv_path).exists():
        return None
    lbl_df = pd.read_csv(csv_path)
    if "study_id" not in lbl_df.columns:
        return None
    out = pd.DataFrame()
    out["study_id"] = lbl_df["study_id"].astype(str)
    for src, harm in LABEL_MAPS["mimic"].items():
        if src in lbl_df.columns:
            out[harm] = _map_uncertainty(lbl_df[src], policy)
        else:
            out[harm] = -1 if policy == "ignore" else 0
    return out.drop_duplicates(subset=["study_id"])


def preprocess_mimic_split(
    meta_csv: Path,
    images_dir: Path,
    cache_dir: Path,
    split_name: str,
    target_size: Tuple[int, int],
    max_samples: int,
    text_section: str,
    official_labels_csv: str,
    uncertainty_policy: str,
    seed: int,
) -> Optional[pd.DataFrame]:
    if not meta_csv.exists():
        print(f"  [SKIP] {split_name}: CSV not found at {meta_csv}")
        return None

    meta = pd.read_csv(meta_csv)
    official_df = _load_mimic_official_labels(official_labels_csv, uncertainty_policy)
    official_map = None
    if official_df is not None:
        official_map = official_df.set_index("study_id").to_dict(orient="index")
        label_source = f"official_chexpert_labeller ({Path(official_labels_csv).name})"
    else:
        label_source = "nlp_keyword_rules"

    print(f"\n[{split_name}] Scanning {len(meta):,} rows from {meta_csv.name} (labels: {label_source})")
    rows = []
    for _, row in tqdm(meta.iterrows(), total=len(meta), desc=f"  Scan {split_name}", leave=False):
        subject_id = str(row.get("subject_id", ""))
        frontal: List[str] = []
        if "AP" in meta.columns:
            frontal.extend(_parse_list_field(row.get("AP", "[]")))
        if "PA" in meta.columns:
            frontal.extend(_parse_list_field(row.get("PA", "[]")))
        if not frontal and "image" in meta.columns:
            frontal.extend(_parse_list_field(row.get("image", "[]")))

        all_imgs = _parse_list_field(row.get("image", "[]"))
        texts = _parse_list_field(row.get("text", "[]"))

        # Map each study_id -> its own radiology report when lengths match
        # (verified 100% alignment across both MIMIC aug CSVs: 64,586/64,586 & 500/500).
        seen_studies: List[str] = []
        for p in all_imgs:
            sid = _extract_study_id(p)
            if sid and sid not in seen_studies:
                seen_studies.append(sid)
        study_text_map: Dict[str, str] = {}
        if len(seen_studies) == len(texts) and seen_studies:
            for sid, txt in zip(seen_studies, texts):
                t = str(txt).strip()
                study_text_map[sid] = t if t else "Chest radiograph. No report available."

        non_empty_texts = [t for t in texts if t and str(t).strip()]
        fallback_combined = " ".join(non_empty_texts) if non_empty_texts else "Chest radiograph. No report available."

        for img_rel in frontal:
            img_rel = img_rel.strip()
            if not img_rel:
                continue
            src = images_dir / img_rel
            if not src.exists():
                continue
            study_id = _extract_study_id(img_rel) or ""
            raw_study_text = study_text_map.get(study_id, fallback_combined)
            report_text = extract_impression_or_full(raw_study_text, mode=text_section)
            rows.append(
                {
                    "image_rel": img_rel,
                    "subject_id": subject_id,
                    "study_id": study_id,
                    "report_text": report_text,
                    "raw_combined": raw_study_text,
                }
            )

    if not rows:
        print(f"  [SKIP] {split_name}: 0 images found under {images_dir}")
        return None

    edf = pd.DataFrame(rows)
    if max_samples > 0 and len(edf) > max_samples:
        edf = edf.sample(max_samples, random_state=seed).reset_index(drop=True)

    valid_rows = []
    out_paths = []
    for _, r in tqdm(edf.iterrows(), total=len(edf), desc=f"  Resize {split_name}", leave=False):
        src = images_dir / r["image_rel"]
        dst = cache_dir / r["image_rel"]
        dst = dst.with_suffix(".png")
        if _resize_to_png(src, dst, target_size):
            valid_rows.append(r)
            out_paths.append(str(dst))

    df = pd.DataFrame(valid_rows).reset_index(drop=True)
    df["image_path"] = out_paths
    df["domain_id"] = 0
    df["dataset"] = "mimic"
    df["label_source"] = label_source

    if official_map is not None:
        matched = 0
        for lbl in HARMONIZED_LABELS:
            df[lbl] = 0
        for i, sid in enumerate(df["study_id"]):
            if sid in official_map:
                matched += 1
                for lbl in HARMONIZED_LABELS:
                    df.at[i, lbl] = int(official_map[sid][lbl])
            else:
                extracted = extract_labels_from_text(df.at[i, "raw_combined"])
                for lbl in HARMONIZED_LABELS:
                    df.at[i, lbl] = int(extracted[lbl])
        print(f"  Matched official CheXpert-labeller labels for {matched:,}/{len(df):,} images.")
    else:
        extracted = df["raw_combined"].apply(extract_labels_from_text)
        for lbl in HARMONIZED_LABELS:
            df[lbl] = extracted.apply(lambda d: int(d[lbl]))

    cols = ["image_path", "subject_id", "study_id", "domain_id", "dataset", "label_source", "report_text"] + HARMONIZED_LABELS
    df = df[cols]
    _print_label_distribution(df, split_name)
    return df


def _find_first_existing(candidates: List[Path]) -> Optional[Path]:
    for c in candidates:
        if c.exists():
            return c
    return None


def _build_filename_index(root: Path) -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for p in root.rglob(ext):
            idx[p.name] = p
    return idx


def preprocess_chexpert(
    chexpert_dir: Path,
    chexpert_csv: str,
    cache_dir: Path,
    target_size: Tuple[int, int],
    max_samples: int,
    uncertainty_policy: str,
    seed: int,
) -> Optional[pd.DataFrame]:
    if not chexpert_dir.exists():
        print(f"  [SKIP] CheXpert: directory not found ({chexpert_dir})")
        return None

    csv_path = Path(chexpert_csv) if chexpert_csv else _find_first_existing(
        [
            chexpert_dir / "valid.csv",
            chexpert_dir / "CheXpert-v1.0-small" / "valid.csv",
            chexpert_dir / "train.csv",
            chexpert_dir / "CheXpert-v1.0-small" / "train.csv",
        ]
    )
    if csv_path is None or not csv_path.exists():
        print(f"  [SKIP] CheXpert: no valid.csv/train.csv found under {chexpert_dir}")
        return None

    raw = pd.read_csv(csv_path)
    if "Frontal/Lateral" in raw.columns:
        raw = raw[raw["Frontal/Lateral"] == "Frontal"].copy()
    if max_samples > 0 and len(raw) > max_samples:
        raw = raw.sample(max_samples, random_state=seed).reset_index(drop=True)

    valid_rows = []
    out_paths = []
    for _, row in tqdm(raw.iterrows(), total=len(raw), desc="  Resize CheXpert", leave=False):
        rel = str(row["Path"]).replace("\\", "/")
        rel_stripped = re.sub(r"^CheXpert-v1\.0(-small)?/", "", rel)
        src = _find_first_existing(
            [
                chexpert_dir / rel,
                chexpert_dir / rel_stripped,
                chexpert_dir.parent / rel,
                csv_path.parent / rel_stripped,
            ]
        )
        if src is None:
            continue
        dst = (cache_dir / rel_stripped).with_suffix(".png")
        if _resize_to_png(src, dst, target_size):
            valid_rows.append(row)
            out_paths.append(str(dst))

    if not valid_rows:
        print(f"  [SKIP] CheXpert: CSV found ({csv_path.name}) but 0 matching images located.")
        return None

    df = pd.DataFrame(valid_rows).reset_index(drop=True)
    df["image_path"] = out_paths
    df["subject_id"] = df["Path"].astype(str).apply(
        lambda p: (re.search(r"patient\d+", p).group(0) if re.search(r"patient\d+", p) else p)
    )
    df["study_id"] = df["Path"].astype(str).apply(
        lambda p: (re.search(r"study\d+", p).group(0) if re.search(r"study\d+", p) else "")
    )
    df["domain_id"] = 1
    df["dataset"] = "chexpert"
    df["label_source"] = f"chexpert_csv ({csv_path.name}, uncertainty={uncertainty_policy})"
    df["report_text"] = "Chest radiograph frontal view."

    for src_col, harm in LABEL_MAPS["chexpert"].items():
        if src_col in df.columns:
            df[harm] = _map_uncertainty(df[src_col], uncertainty_policy)
        else:
            df[harm] = -1

    cols = ["image_path", "subject_id", "study_id", "domain_id", "dataset", "label_source", "report_text"] + HARMONIZED_LABELS
    df = df[cols]
    _print_label_distribution(df, "CheXpert (cross-val)")
    return df


def _resize_zip_member_to_png(
    zf: zipfile.ZipFile, member: str, dst: Path, size: Tuple[int, int]
) -> bool:
    if dst.exists():
        return True
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(member) as fh:
            img = Image.open(io.BytesIO(fh.read())).convert("L").resize(size, Image.LANCZOS)
        img.save(str(dst), format="PNG", optimize=True)
        return True
    except Exception:
        return False


def _finalize_chestxray14_df(
    valid_rows: List[pd.Series],
    out_paths: List[str],
    img_col: str,
    csv_label: str,
) -> pd.DataFrame:
    df = pd.DataFrame(valid_rows).reset_index(drop=True)
    df["image_path"] = out_paths
    if "Patient ID" in df.columns:
        df["subject_id"] = df["Patient ID"].astype(str)
    else:
        df["subject_id"] = df[img_col].astype(str).apply(lambda s: s.split("_")[0])
    df["study_id"] = df[img_col].astype(str)
    df["domain_id"] = 2
    df["dataset"] = "chestxray14"
    df["label_source"] = f"chestxray14_csv ({csv_label}; 9 shared classes, Fracture=-1)"
    df["report_text"] = "Chest radiograph frontal view."

    for lbl in HARMONIZED_LABELS:
        df[lbl] = -1 if lbl == "Fracture" else 0
    for i, row in df.iterrows():
        findings = {f.strip() for f in str(row.get("Finding Labels", "")).split("|")}
        for src_lbl, harm in LABEL_MAPS["chestxray14"].items():
            if src_lbl in findings:
                df.at[i, harm] = 1

    cols = ["image_path", "subject_id", "study_id", "domain_id", "dataset", "label_source", "report_text"] + HARMONIZED_LABELS
    df = df[cols]
    _print_label_distribution(df, "ChestX-ray14 (cross-test)")
    return df


def preprocess_chestxray14_from_zip(
    zip_path: Path,
    cache_dir: Path,
    target_size: Tuple[int, int],
    max_samples: int,
    seed: int,
) -> Optional[pd.DataFrame]:
    if not zip_path.exists():
        print(f"  [SKIP] ChestX-ray14 zip not found ({zip_path})")
        return None

    print(f"\n[ChestX-ray14 ZIP] Reading metadata directly from {zip_path.name} (no full extract needed) ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        csv_members = [n for n in names if n.lower().endswith("data_entry_2017.csv")]
        if not csv_members:
            print(f"  [SKIP] ChestX-ray14 zip: Data_Entry_2017.csv not found inside {zip_path.name}")
            return None
        csv_member = csv_members[0]
        img_index = {
            Path(n).name: n
            for n in names
            if n.lower().endswith((".png", ".jpg", ".jpeg"))
        }
        print(f"  Indexed {len(img_index):,} image entries across all shards in zip.")

        with zf.open(csv_member) as fh:
            raw = pd.read_csv(fh)
        img_col = "Image Index" if "Image Index" in raw.columns else raw.columns[0]
        raw = raw[raw[img_col].isin(img_index)].copy()
        if raw.empty:
            print("  [SKIP] ChestX-ray14 zip: CSV rows do not match any image entries.")
            return None

        if max_samples > 0 and len(raw) > max_samples:
            raw = raw.sample(max_samples, random_state=seed).reset_index(drop=True)

        valid_rows = []
        out_paths = []
        for _, row in tqdm(raw.iterrows(), total=len(raw), desc="  Resize ChestX-ray14 (zip)", leave=False):
            fname = str(row[img_col])
            member = img_index[fname]
            dst = (cache_dir / fname).with_suffix(".png")
            if _resize_zip_member_to_png(zf, member, dst, target_size):
                valid_rows.append(row)
                out_paths.append(str(dst))

    if not valid_rows:
        print("  [SKIP] ChestX-ray14 zip: 0 images extracted.")
        return None
    return _finalize_chestxray14_df(valid_rows, out_paths, img_col, f"{zip_path.name}:{csv_member}")


def preprocess_chestxray14(
    cxr14_dir: Path,
    cxr14_csv: str,
    cache_dir: Path,
    target_size: Tuple[int, int],
    max_samples: int,
    seed: int,
) -> Optional[pd.DataFrame]:
    if not cxr14_dir.exists():
        print(f"  [SKIP] ChestX-ray14: directory not found ({cxr14_dir})")
        return None

    csv_path = Path(cxr14_csv) if cxr14_csv else _find_first_existing(
        list(cxr14_dir.rglob("Data_Entry_2017*.csv"))
    )
    if csv_path is None or not csv_path.exists():
        print(f"  [SKIP] ChestX-ray14: Data_Entry_2017.csv not found under {cxr14_dir}")
        return None

    print(f"\n[ChestX-ray14] Indexing images recursively under {cxr14_dir} ...")
    img_index = _build_filename_index(cxr14_dir)
    if not img_index:
        print(f"  [SKIP] ChestX-ray14: 0 images found under {cxr14_dir}")
        return None
    print(f"  Indexed {len(img_index):,} image files.")

    raw = pd.read_csv(csv_path)
    img_col = "Image Index" if "Image Index" in raw.columns else raw.columns[0]
    raw = raw[raw[img_col].isin(img_index)].copy()
    if raw.empty:
        print("  [SKIP] ChestX-ray14: CSV rows do not match any indexed filenames.")
        return None

    if max_samples > 0 and len(raw) > max_samples:
        raw = raw.sample(max_samples, random_state=seed).reset_index(drop=True)

    valid_rows = []
    out_paths = []
    for _, row in tqdm(raw.iterrows(), total=len(raw), desc="  Resize ChestX-ray14", leave=False):
        fname = str(row[img_col])
        src = img_index[fname]
        dst = (cache_dir / fname).with_suffix(".png")
        if _resize_to_png(src, dst, target_size):
            valid_rows.append(row)
            out_paths.append(str(dst))

    if not valid_rows:
        print("  [SKIP] ChestX-ray14: 0 images resized.")
        return None
    return _finalize_chestxray14_df(valid_rows, out_paths, img_col, csv_path.name)


def run_preprocess(args: argparse.Namespace) -> Dict[str, pd.DataFrame]:
    ws = Path(args.workspace_dir)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ws / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = out_dir / "image_cache"

    print("=" * 64)
    print("PREPROCESSING DATASETS")
    print("=" * 64)

    manifests: Dict[str, pd.DataFrame] = {}

    mimic_train = preprocess_mimic_split(
        meta_csv=ws / args.mimic_train_csv,
        images_dir=ws / args.mimic_images_dir,
        cache_dir=cache_root / "mimic",
        split_name="MIMIC-CXR train",
        target_size=(224, 224),
        max_samples=args.max_samples,
        text_section=args.text_section,
        official_labels_csv=args.mimic_chexpert_csv,
        uncertainty_policy=args.uncertainty,
        seed=args.seed,
    )
    if mimic_train is not None:
        p = out_dir / "manifest_mimic_train.csv"
        mimic_train.to_csv(p, index=False)
        manifests["mimic_train"] = mimic_train
        print(f"  Saved {p}")

    mimic_val = preprocess_mimic_split(
        meta_csv=ws / args.mimic_val_csv,
        images_dir=ws / args.mimic_images_dir,
        cache_dir=cache_root / "mimic",
        split_name="MIMIC-CXR held-out val",
        target_size=(224, 224),
        max_samples=0,
        text_section=args.text_section,
        official_labels_csv=args.mimic_chexpert_csv,
        uncertainty_policy=args.uncertainty,
        seed=args.seed,
    )
    if mimic_val is not None:
        p = out_dir / "manifest_mimic_val.csv"
        mimic_val.to_csv(p, index=False)
        manifests["mimic_val"] = mimic_val
        print(f"  Saved {p}")

    chexpert = preprocess_chexpert(
        chexpert_dir=ws / args.chexpert_dir,
        chexpert_csv=args.chexpert_csv,
        cache_dir=cache_root / "chexpert",
        target_size=(224, 224),
        max_samples=args.max_samples,
        uncertainty_policy=args.uncertainty,
        seed=args.seed,
    )
    if chexpert is not None:
        p = out_dir / "manifest_chexpert.csv"
        chexpert.to_csv(p, index=False)
        manifests["chexpert"] = chexpert
        print(f"  Saved {p}")

    if args.chestxray14_zip:
        cxr14 = preprocess_chestxray14_from_zip(
            zip_path=Path(args.chestxray14_zip),
            cache_dir=cache_root / "chestxray14",
            target_size=(224, 224),
            max_samples=args.max_samples,
            seed=args.seed,
        )
    else:
        cxr14 = preprocess_chestxray14(
            cxr14_dir=ws / args.chestxray14_dir,
            cxr14_csv=args.chestxray14_csv,
            cache_dir=cache_root / "chestxray14",
            target_size=(224, 224),
            max_samples=args.max_samples,
            seed=args.seed,
        )
    if cxr14 is not None:
        p = out_dir / "manifest_chestxray14.csv"
        cxr14.to_csv(p, index=False)
        manifests["chestxray14"] = cxr14
        print(f"  Saved {p}")

    return manifests


def load_manifests(out_dir: Path) -> Dict[str, pd.DataFrame]:
    mapping = {
        "mimic_train": "manifest_mimic_train.csv",
        "mimic_val": "manifest_mimic_val.csv",
        "chexpert": "manifest_chexpert.csv",
        "chestxray14": "manifest_chestxray14.csv",
    }
    dfs: Dict[str, pd.DataFrame] = {}
    for key, fname in mapping.items():
        p = out_dir / fname
        if p.exists():
            df = pd.read_csv(p)
            df["subject_id"] = df["subject_id"].astype(str)
            dfs[key] = df
    return dfs


# =============================================================================
# MODEL & DATASET (lazy torch imports so `--mode check` stays informative)
# =============================================================================

def build_components():
    import torch
    import torch.nn as nn
    from torch.autograd import Function
    from torch.utils.data import Dataset
    from torchvision import models, transforms
    from transformers import AutoModel

    class GradRevFn(Function):
        @staticmethod
        def forward(ctx, x, alpha):
            ctx.alpha = alpha
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            return grad.neg() * ctx.alpha, None

    class GradReverse(nn.Module):
        def forward(self, x, alpha=1.0):
            return GradRevFn.apply(x, alpha)

    class CXRDataset(Dataset):
        def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = 64, transform=None):
            self.df = df.reset_index(drop=True)
            self.tokenizer = tokenizer
            self.max_len = max_len
            self.transform = transform

        def __len__(self) -> int:
            return len(self.df)

        def __getitem__(self, idx: int):
            row = self.df.iloc[idx]
            img = Image.open(row["image_path"]).convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
            enc = self.tokenizer(
                str(row["report_text"]),
                max_length=self.max_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            labels = torch.tensor([float(row[l]) for l in HARMONIZED_LABELS], dtype=torch.float32)
            domain_id = torch.tensor(int(row["domain_id"]), dtype=torch.long)
            return img, enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0), labels, domain_id

    def get_transforms(train: bool):
        if train:
            return transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(10),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        return transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    class ImageEncoder(nn.Module):
        def __init__(self, embed_dim: int = 128):
            super().__init__()
            base = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
            children = list(base.features.children())
            for layer in children[:-3]:
                for p in layer.parameters():
                    p.requires_grad = False
            in_f = base.classifier[0].in_features
            base.classifier = nn.Identity()
            self.encoder = base
            self.projector = nn.Sequential(
                nn.Linear(in_f, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.ReLU(),
            )

        def forward(self, x):
            return self.projector(self.encoder(x))

    class TextEncoder(nn.Module):
        def __init__(self, model_name: str = "emilyalsentzer/Bio_ClinicalBERT", embed_dim: int = 128):
            super().__init__()
            self.bert = AutoModel.from_pretrained(model_name)
            for p in self.bert.parameters():
                p.requires_grad = False
            for layer in self.bert.encoder.layer[-2:]:
                for p in layer.parameters():
                    p.requires_grad = True
            bert_dim = self.bert.config.hidden_size
            self.proj = nn.Sequential(
                nn.Linear(bert_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.ReLU(),
            )

        def forward(self, input_ids, attention_mask):
            out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            return self.proj(out.last_hidden_state[:, 0, :])

    class BidirectionalFusion(nn.Module):
        def __init__(self, embed_dim: int = 128, use_ffn: bool = False):
            super().__init__()
            self.img2txt = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
            self.txt2img = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
            self.norm1 = nn.LayerNorm(embed_dim)
            self.norm2 = nn.LayerNorm(embed_dim)
            self.use_ffn = use_ffn
            if use_ffn:
                self.ffn = nn.Sequential(
                    nn.LayerNorm(embed_dim * 2),
                    nn.Linear(embed_dim * 2, embed_dim * 2),
                    nn.ReLU(),
                    nn.Linear(embed_dim * 2, embed_dim * 2),
                )

        def forward(self, img, txt):
            iq, tq = img.unsqueeze(1), txt.unsqueeze(1)
            if_att, _ = self.img2txt(iq, tq, tq)
            tf_att, _ = self.txt2img(tq, iq, iq)
            v_p = self.norm1(if_att.squeeze(1) + img)
            t_p = self.norm2(tf_att.squeeze(1) + txt)
            fused = torch.cat([v_p, t_p], dim=-1)
            return self.ffn(fused) if self.use_ffn else fused

    class DomainAdversary(nn.Module):
        def __init__(self, in_dim: int, num_domains: int = 3, dropout: float = 0.3):
            super().__init__()
            self.grl = GradReverse()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, num_domains),
            )

        def forward(self, x, alpha: float = 1.0):
            return self.net(self.grl(x, alpha))

    class DatasetConditionedHead(nn.Module):
        def __init__(self, in_dim: int, num_classes: int = 10, num_domains: int = 3, dropout: float = 0.3):
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(in_dim, in_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.head = nn.Linear(in_dim // 2, num_classes)
            self.domain_bias = nn.Embedding(num_domains, num_classes)
            nn.init.zeros_(self.domain_bias.weight)

        def forward(self, x, domain_ids):
            return self.head(self.shared(x)) + self.domain_bias(domain_ids)

    class LinearHead(nn.Module):
        def __init__(self, in_dim: int, num_classes: int = 10, dropout: float = 0.3):
            super().__init__()
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, num_classes))

        def forward(self, x, domain_ids):
            return self.net(x)

    class ClinFuseCXR(nn.Module):
        def __init__(
            self,
            variant: str = "cross_attn",
            head_type: str = "conditioned",
            fusion_type: str = "mha",
            text_encoder_name: str = "emilyalsentzer/Bio_ClinicalBERT",
            embed_dim: int = 128,
            num_classes: int = 10,
            num_domains: int = 3,
            dropout: float = 0.3,
        ):
            super().__init__()
            self.variant = variant
            self.img_enc = ImageEncoder(embed_dim) if variant != "text_only" else None
            self.txt_enc = TextEncoder(text_encoder_name, embed_dim) if variant != "image_only" else None

            if variant == "cross_attn":
                self.fusion = BidirectionalFusion(embed_dim, use_ffn=(fusion_type == "ffn_concat"))
                fused_dim = embed_dim * 2
            elif variant == "concat":
                self.fusion = None
                fused_dim = embed_dim * 2
            else:
                self.fusion = None
                fused_dim = embed_dim

            self.domain_h = DomainAdversary(fused_dim, num_domains, dropout)
            if head_type == "conditioned":
                self.clf = DatasetConditionedHead(fused_dim, num_classes, num_domains, dropout)
            else:
                self.clf = LinearHead(fused_dim, num_classes, dropout)

        def forward(self, imgs, iids, amask, domain_ids, alpha: float = 1.0):
            if self.variant == "image_only":
                fused = self.img_enc(imgs)
            elif self.variant == "text_only":
                fused = self.txt_enc(iids, amask)
            elif self.variant == "concat":
                fused = torch.cat([self.img_enc(imgs), self.txt_enc(iids, amask)], dim=-1)
            else:
                fused = self.fusion(self.img_enc(imgs), self.txt_enc(iids, amask))
            logits = self.clf(fused, domain_ids)
            dom_logits = self.domain_h(fused, alpha)
            return logits, dom_logits

    return CXRDataset, get_transforms, ClinFuseCXR


def parameter_breakdown(model) -> Dict[str, Dict[str, int]]:
    breakdown: Dict[str, Dict[str, int]] = {}
    total_all = 0
    train_all = 0
    for name, module in model.named_children():
        t = sum(p.numel() for p in module.parameters())
        tr = sum(p.numel() for p in module.parameters() if p.requires_grad)
        breakdown[name] = {"total": int(t), "trainable": int(tr)}
        total_all += t
        train_all += tr
    breakdown["_summary"] = {"total": int(total_all), "trainable": int(train_all)}
    return breakdown


def print_parameter_breakdown(breakdown: Dict[str, Dict[str, int]]) -> None:
    print("\n  Model Parameter Breakdown:")
    print(f"    {'Component':<14} {'Total':>14} {'Trainable':>14}")
    print(f"    {'-' * 44}")
    for name, d in breakdown.items():
        if name == "_summary":
            continue
        print(f"    {name:<14} {d['total']:>14,} {d['trainable']:>14,}")
    s = breakdown["_summary"]
    print(f"    {'-' * 44}")
    print(f"    {'TOTAL':<14} {s['total']:>14,} {s['trainable']:>14,}")


# =============================================================================
# LOSS, EVALUATION & BOOTSTRAP CONFIDENCE INTERVALS
# =============================================================================

def compute_masked_bce(logits, labels, pos_weight=None):
    import torch
    import torch.nn.functional as F

    mask = (labels >= 0).float()
    safe_labels = labels.clamp(min=0.0)
    loss_mat = F.binary_cross_entropy_with_logits(
        logits, safe_labels, pos_weight=pos_weight, reduction="none"
    )
    denom = mask.sum().clamp(min=1.0)
    return (loss_mat * mask).sum() / denom


def compute_metrics_with_bootstrap(
    truth: np.ndarray,
    probs: np.ndarray,
    n_bootstrap: int = 0,
    seed: int = 42,
) -> Dict:
    from sklearn.metrics import roc_auc_score

    per_class: Dict[str, Optional[float]] = {}
    counts: Dict[str, Dict[str, int]] = {}
    valid_indices: List[int] = []

    for i, lbl in enumerate(HARMONIZED_LABELS):
        mask = truth[:, i] >= 0
        yt = truth[mask, i]
        yp = probs[mask, i]
        n_pos = int((yt == 1).sum())
        n_neg = int((yt == 0).sum())
        n_ign = int((~mask).sum())
        counts[lbl] = {"pos": n_pos, "neg": n_neg, "ignored": n_ign}
        if n_pos == 0 or n_neg == 0:
            per_class[lbl] = None
        else:
            per_class[lbl] = round(float(roc_auc_score(yt, yp)), 4)
            valid_indices.append(i)

    valid_vals = [per_class[HARMONIZED_LABELS[i]] for i in valid_indices]
    mean_auc = round(float(np.mean(valid_vals)), 4) if valid_vals else None

    result: Dict = {
        "mean_auc": mean_auc,
        "num_evaluated_classes": len(valid_indices),
        "per_class": per_class,
        "counts": counts,
    }

    if n_bootstrap > 0 and valid_indices:
        rng = np.random.default_rng(seed)
        n = len(truth)
        boot_means: List[float] = []
        boot_per_cls: Dict[int, List[float]] = {i: [] for i in valid_indices}
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            fold_aucs = []
            for i in valid_indices:
                yt = truth[idx, i]
                yp = probs[idx, i]
                m = yt >= 0
                yt, yp = yt[m], yp[m]
                if yt.size > 0 and (yt == 1).any() and (yt == 0).any():
                    a = float(roc_auc_score(yt, yp))
                    boot_per_cls[i].append(a)
                    fold_aucs.append(a)
            if fold_aucs:
                boot_means.append(float(np.mean(fold_aucs)))

        if boot_means:
            result["bootstrap_n"] = n_bootstrap
            result["mean_auc_ci95"] = [
                round(float(np.percentile(boot_means, 2.5)), 4),
                round(float(np.percentile(boot_means, 97.5)), 4),
            ]
        per_class_ci: Dict[str, Optional[List[float]]] = {}
        for i, lbl in enumerate(HARMONIZED_LABELS):
            vals = boot_per_cls.get(i, [])
            if len(vals) >= 10:
                per_class_ci[lbl] = [
                    round(float(np.percentile(vals, 2.5)), 4),
                    round(float(np.percentile(vals, 97.5)), 4),
                ]
            else:
                per_class_ci[lbl] = None
        result["per_class_ci95"] = per_class_ci

    return result


# =============================================================================
# TRAINING & EVALUATION
# =============================================================================

def _dann_alpha(epoch: int, total_epochs: int) -> float:
    p = epoch / max(1, total_epochs)
    return float(2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)


def train_and_evaluate_variant(
    variant: str,
    dfs: Dict[str, pd.DataFrame],
    args: argparse.Namespace,
    out_dir: Path,
) -> Dict:
    from copy import deepcopy

    import torch
    import torch.nn as nn
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    device = get_device(args.device, args.cpu_threads)
    CXRDataset, get_transforms, ClinFuseCXR = build_components()
    tokenizer = AutoTokenizer.from_pretrained(args.text_encoder)

    if "mimic_train" not in dfs:
        raise RuntimeError("manifest_mimic_train.csv not found. Run `--mode preprocess` first.")

    train_pool = dfs["mimic_train"].copy()
    groups = train_pool["subject_id"].astype(str).to_numpy()
    n_patients = len(set(groups))

    if args.folds > 1:
        gkf = GroupKFold(n_splits=min(args.folds, n_patients))
        splits = list(gkf.split(train_pool, groups=groups))
    else:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed)
        splits = list(gss.split(train_pool, groups=groups))

    external_sets: List[Tuple[str, pd.DataFrame]] = []
    if "mimic_val" in dfs:
        external_sets.append(("MIMIC (held-out val)", dfs["mimic_val"]))
    if "chexpert" in dfs:
        external_sets.append(("CheXpert (cross-val)", dfs["chexpert"]))
    if "chestxray14" in dfs:
        external_sets.append(("ChestX-ray14 (cross-test)", dfs["chestxray14"]))

    print("\n" + "=" * 68)
    print(f"RUN: variant={variant} | head={args.head} | fusion={args.fusion} | device={device}")
    print(f"     folds={len(splits)} (patient-level by subject_id) | bootstrap={args.bootstrap}")
    print(f"     bs={args.batch_size} | lr={args.lr} | wd={args.weight_decay} | epochs={args.epochs}")
    print("=" * 68)

    fold_results = []
    for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
        set_seed(args.seed + fold_idx - 1)
        tr_df = train_pool.iloc[tr_idx].reset_index(drop=True)
        va_df = train_pool.iloc[va_idx].reset_index(drop=True)
        overlap = set(tr_df["subject_id"]).intersection(set(va_df["subject_id"]))
        assert not overlap, f"Patient leakage detected: {len(overlap)} shared subject_ids!"

        unique_domains = sorted(tr_df["domain_id"].unique().tolist())
        dann_active = len(unique_domains) >= 2 or args.force_dann
        maml_active = len(unique_domains) >= 2
        if not dann_active:
            print(
                f"\n  [INFO] Fold {fold_idx}: only domain_id={unique_domains} in train set; "
                "DANN and MAML are disabled (pass --force-dann only for ablation)."
            )

        tr_loader = DataLoader(
            CXRDataset(tr_df, tokenizer, args.max_text_len, get_transforms(True)),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        va_loader = DataLoader(
            CXRDataset(va_df, tokenizer, args.max_text_len, get_transforms(False)),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        model = ClinFuseCXR(
            variant=variant,
            head_type=args.head,
            fusion_type=args.fusion,
            text_encoder_name=args.text_encoder,
            embed_dim=args.embed_dim,
            num_classes=len(HARMONIZED_LABELS),
            num_domains=3,
            dropout=args.dropout,
        ).to(device)

        p_breakdown = parameter_breakdown(model)
        if fold_idx == 1:
            print_parameter_breakdown(p_breakdown)

        # Masked balanced BCE weights
        label_mat = tr_df[HARMONIZED_LABELS].to_numpy(dtype=np.float32)
        pos_counts = (label_mat == 1).sum(axis=0)
        neg_counts = (label_mat == 0).sum(axis=0)
        pos_w = np.where(pos_counts > 0, neg_counts / (pos_counts + 1e-6), 1.0)
        pos_w = np.clip(pos_w, 0.5, 20.0)
        pos_weight_t = torch.tensor(pos_w, dtype=torch.float32, device=device)

        dom_crit = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=max(2, args.epochs // 2), T_mult=1
        )

        ckpt_path = out_dir / f"best_{variant}_fold{fold_idx}.pth"
        resume_path = out_dir / f"resume_{variant}_fold{fold_idx}.pth"
        best_auc = -1.0
        best_epoch = 0
        no_improve = 0
        start_epoch = 1
        history = []

        if args.resume:
            load_target = resume_path if resume_path.exists() else (ckpt_path if ckpt_path.exists() else None)
            if load_target is not None:
                rc = torch.load(load_target, map_location=device, weights_only=False)
                model.load_state_dict(rc["model_state"])
                start_epoch = int(rc.get("epoch", 0)) + 1
                best_auc = float(rc.get("best_auc", rc.get("val_auc", -1.0)))
                best_epoch = int(rc.get("best_epoch", rc.get("epoch", 0)))
                no_improve = int(rc.get("no_improve", 0))
                history = list(rc.get("history", []))
                if "optimizer_state" in rc:
                    optimizer.load_state_dict(rc["optimizer_state"])
                if "scheduler_state" in rc:
                    scheduler.load_state_dict(rc["scheduler_state"])
                else:
                    for _ in range(start_epoch - 1):
                        scheduler.step()
                print(
                    f"  [RESUME] Loaded {load_target.name}: starting at epoch {start_epoch}/{args.epochs} "
                    f"(best_auc={best_auc:.4f} @ ep {best_epoch}, no_improve={no_improve})"
                )

        @torch.no_grad()
        def _eval_loader(loader):
            model.eval()
            total_loss = 0.0
            all_p, all_l = [], []
            for imgs, iids, amask, labels, domains in loader:
                imgs = imgs.to(device)
                iids = iids.to(device)
                amask = amask.to(device)
                labels = labels.to(device)
                domains = domains.to(device)
                logits, _ = model(imgs, iids, amask, domains)
                total_loss += float(compute_masked_bce(logits, labels, pos_weight_t).item())
                all_p.append(torch.sigmoid(logits).cpu().numpy())
                all_l.append(labels.cpu().numpy())
            avg_loss = total_loss / max(1, len(loader))
            return avg_loss, np.concatenate(all_l), np.concatenate(all_p)

        print(f"\n  Fold {fold_idx}/{len(splits)}: train={len(tr_df):,} ({tr_df['subject_id'].nunique():,} pts), "
              f"val={len(va_df):,} ({va_df['subject_id'].nunique():,} pts)")
        print(f"  {'Ep':>3} {'TrLoss':>8} {'ValLoss':>8} {'ValAUC':>8} {'Time':>7}")
        print("  " + "-" * 40)

        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.time()
            model.train()
            alpha = _dann_alpha(epoch, args.epochs)
            tr_loss_sum = 0.0
            steps = 0

            for step, (imgs, iids, amask, labels, domains) in enumerate(
                tqdm(tr_loader, desc=f"  F{fold_idx}E{epoch:02d}", leave=False)
            ):
                imgs = imgs.to(device)
                iids = iids.to(device)
                amask = amask.to(device)
                labels = labels.to(device)
                domains = domains.to(device)

                optimizer.zero_grad()
                logits, dom_logits = model(imgs, iids, amask, domains, alpha)
                cls_loss = compute_masked_bce(logits, labels, pos_weight_t)
                loss = cls_loss

                if dann_active and args.lambda_domain > 0:
                    loss = loss + args.lambda_domain * dom_crit(dom_logits, domains)

                if maml_active and args.lambda_meta > 0 and (step % 5 == 0):
                    non_primary = domains != 0
                    if int(non_primary.sum().item()) >= 2:
                        fast = deepcopy(model)
                        f_opt = torch.optim.SGD(
                            [p for p in fast.parameters() if p.requires_grad], lr=args.meta_lr
                        )
                        for _ in range(args.meta_steps):
                            fl, _ = fast(imgs[non_primary], iids[non_primary], amask[non_primary], domains[non_primary])
                            fl_loss = compute_masked_bce(fl, labels[non_primary], pos_weight_t)
                            f_opt.zero_grad()
                            fl_loss.backward()
                            f_opt.step()
                        ml, _ = fast(imgs[non_primary], iids[non_primary], amask[non_primary], domains[non_primary])
                        loss = loss + args.lambda_meta * compute_masked_bce(ml, labels[non_primary], pos_weight_t)
                        del fast

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tr_loss_sum += float(loss.item())
                steps += 1

            scheduler.step()
            val_loss, vt, vp = _eval_loader(va_loader)
            val_m = compute_metrics_with_bootstrap(vt, vp, n_bootstrap=0)
            val_auc = val_m["mean_auc"] if val_m["mean_auc"] is not None else 0.0
            elapsed = int(time.time() - t0)
            tr_loss = tr_loss_sum / max(1, steps)

            history.append(
                {
                    "epoch": epoch,
                    "tr_loss": round(tr_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "val_auc": val_auc,
                    "elapsed_s": elapsed,
                }
            )
            print(f"  {epoch:>3} {tr_loss:>8.4f} {val_loss:>8.4f} {val_auc:>8.4f} {elapsed:>5}s")

            if val_auc > best_auc + 1e-3:
                best_auc = val_auc
                best_epoch = epoch
                no_improve = 0
                torch.save({"epoch": epoch, "val_auc": best_auc, "model_state": model.state_dict()}, ckpt_path)
            else:
                no_improve += 1

            # Always save rolling resume checkpoint after each epoch so restarts never lose progress.
            torch.save(
                {
                    "epoch": epoch,
                    "best_auc": best_auc,
                    "best_epoch": best_epoch,
                    "no_improve": no_improve,
                    "history": history,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                },
                resume_path,
            )

            if no_improve >= args.patience:
                print(f"  Early stopping triggered at epoch {epoch} (best={best_auc:.4f} @ ep {best_epoch}).")
                break
            gc.collect()

        # Reload exact best checkpoint for final evaluation
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])

        eval_dict: Dict[str, Dict] = {}
        val_loss, vt, vp = _eval_loader(va_loader)
        val_metrics = compute_metrics_with_bootstrap(vt, vp, n_bootstrap=args.bootstrap, seed=args.seed + fold_idx)
        val_metrics["loss"] = round(val_loss, 4)
        val_metrics["n_images"] = len(va_df)
        val_metrics["n_patients"] = int(va_df["subject_id"].nunique())
        eval_dict["MIMIC (in-domain val)"] = val_metrics

        for tag, edf in external_sets:
            eloader = DataLoader(
                CXRDataset(edf, tokenizer, args.max_text_len, get_transforms(False)),
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
            )
            eloss, et, ep = _eval_loader(eloader)
            em = compute_metrics_with_bootstrap(et, ep, n_bootstrap=args.bootstrap, seed=args.seed + fold_idx)
            em["loss"] = round(eloss, 4)
            em["n_images"] = len(edf)
            em["n_patients"] = int(edf["subject_id"].nunique())
            em["label_source"] = str(edf["label_source"].iloc[0]) if "label_source" in edf.columns else "unknown"
            eval_dict[tag] = em

        fold_results.append(
            {
                "fold": fold_idx,
                "best_epoch": best_epoch,
                "best_val_auc": best_auc,
                "dann_active": dann_active,
                "maml_active": maml_active,
                "history": history,
                "evaluation": eval_dict,
                "checkpoint": str(Path(args.output_dir) / ckpt_path.name).replace("\\", "/"),
            }
        )

    # Aggregate across folds
    agg: Dict[str, Dict] = {}
    all_tags = list(fold_results[0]["evaluation"].keys())
    for tag in all_tags:
        means = [f["evaluation"][tag]["mean_auc"] for f in fold_results if f["evaluation"][tag]["mean_auc"] is not None]
        per_cls_agg: Dict[str, Optional[float]] = {}
        for lbl in HARMONIZED_LABELS:
            vals = [
                f["evaluation"][tag]["per_class"][lbl]
                for f in fold_results
                if f["evaluation"][tag]["per_class"][lbl] is not None
            ]
            per_cls_agg[lbl] = round(float(np.mean(vals)), 4) if vals else None
        agg[tag] = {
            "mean_auc": round(float(np.mean(means)), 4) if means else None,
            "std_auc": round(float(np.std(means)), 4) if len(means) > 1 else 0.0,
            "per_class": per_cls_agg,
        }

    report = {
        "config": {
            "variant": variant,
            "head": args.head,
            "fusion": args.fusion,
            "folds": len(splits),
            "bootstrap": args.bootstrap,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "epochs": args.epochs,
            "patience": args.patience,
            "embed_dim": args.embed_dim,
            "max_text_len": args.max_text_len,
            "dropout": args.dropout,
            "lambda_domain": args.lambda_domain,
            "lambda_meta": args.lambda_meta,
            "text_section": args.text_section,
            "uncertainty": args.uncertainty,
            "device": str(device),
            "seed": args.seed,
            "label_source_mimic": str(train_pool["label_source"].iloc[0]) if "label_source" in train_pool.columns else "unknown",
        },
        "parameters": p_breakdown,
        "aggregate": agg,
        "folds": fold_results,
    }

    out_path = out_dir / f"results_{variant}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Saved results to {out_path}")
    for tag, d in agg.items():
        print(f"  [{tag}] mean AUC = {d['mean_auc']} (std={d['std_auc']})")
    return report


# =============================================================================
# CHECK MODE (SAFE DRY-RUN INSPECTION)
# =============================================================================

def run_check(args: argparse.Namespace) -> None:
    ws = Path(args.workspace_dir)
    print("=" * 64)
    print("ENVIRONMENT & DATASET CHECK")
    print("=" * 64)

    for pkg in ("torch", "torchvision", "transformers", "sklearn", "pandas", "PIL"):
        try:
            __import__(pkg)
            print(f"  [OK] {pkg}")
        except ImportError:
            print(f"  [MISSING] {pkg}")

    print("\nDataset paths:")
    for label, rel in [
        ("MIMIC images dir", args.mimic_images_dir),
        ("MIMIC train CSV", args.mimic_train_csv),
        ("MIMIC val CSV", args.mimic_val_csv),
        ("MIMIC CheXpert CSV (opt)", args.mimic_chexpert_csv),
        ("CheXpert dir", args.chexpert_dir),
        ("ChestX-ray14 dir", args.chestxray14_dir),
        ("ChestX-ray14 zip (opt)", args.chestxray14_zip),
    ]:
        if not rel:
            print(f"  [NOT SET] {label}")
            continue
        p = Path(rel) if Path(rel).is_absolute() else ws / rel
        if p.is_file():
            print(f"  [FILE OK] {label}: {p} ({p.stat().st_size / (1024**2):.1f} MB)")
        elif p.is_dir():
            n_files = sum(1 for _ in p.rglob("*") if _.is_file())
            print(f"  [DIR]     {label}: {p} ({n_files:,} files)")
        else:
            print(f"  [MISSING] {label}: {p}")

    # Optional parameter breakdown if torch + transformers are installed
    try:
        _, _, ClinFuseCXR = build_components()
        m = ClinFuseCXR(
            variant=args.variant,
            head_type=args.head,
            fusion_type=args.fusion,
            text_encoder_name=args.text_encoder,
            embed_dim=args.embed_dim,
            num_classes=len(HARMONIZED_LABELS),
            num_domains=3,
            dropout=args.dropout,
        )
        print_parameter_breakdown(parameter_breakdown(m))
    except Exception as exc:
        print(f"\n  (Skipping live model instantiation: {exc})")


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ClinFuse-CXR v2 (paper-aligned, leakage-free)")
    p.add_argument("--mode", choices=["check", "preprocess", "train", "ablate", "all"], default="check")
    p.add_argument("--workspace-dir", default=DEFAULT_PATHS["workspace_dir"])
    p.add_argument("--output-dir", default=DEFAULT_PATHS["output_dir"])
    p.add_argument("--mimic-images-dir", default=DEFAULT_PATHS["mimic_images_dir"])
    p.add_argument("--mimic-train-csv", default=DEFAULT_PATHS["mimic_train_csv"])
    p.add_argument("--mimic-val-csv", default=DEFAULT_PATHS["mimic_val_csv"])
    p.add_argument("--mimic-chexpert-csv", default=DEFAULT_PATHS["mimic_chexpert_csv"])
    p.add_argument("--chexpert-dir", default=DEFAULT_PATHS["chexpert_dir"])
    p.add_argument("--chexpert-csv", default=DEFAULT_PATHS["chexpert_csv"])
    p.add_argument("--chestxray14-dir", default=DEFAULT_PATHS["chestxray14_dir"])
    p.add_argument("--chestxray14-csv", default=DEFAULT_PATHS["chestxray14_csv"])
    p.add_argument("--chestxray14-zip", default=DEFAULT_PATHS["chestxray14_zip"])

    p.add_argument("--variant", choices=["cross_attn", "concat", "image_only", "text_only"], default="cross_attn")
    p.add_argument("--head", choices=["conditioned", "linear"], default="conditioned")
    p.add_argument("--fusion", choices=["mha", "ffn_concat"], default="mha")
    p.add_argument("--text-encoder", default="emilyalsentzer/Bio_ClinicalBERT")
    p.add_argument("--text-section", choices=["impression_first", "full"], default="impression_first")
    p.add_argument("--uncertainty", choices=["ones", "zeros", "ignore"], default="ignore")
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--max-text-len", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--max-samples", type=int, default=12000)

    p.add_argument("--folds", type=int, default=1, help="Use 5 for 5-fold patient-level CV")
    p.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples for 95% CIs (0 to disable)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--lambda-domain", type=float, default=0.1)
    p.add_argument("--lambda-meta", type=float, default=0.05)
    p.add_argument("--meta-lr", type=float, default=1e-3)
    p.add_argument("--meta-steps", type=int, default=2)
    p.add_argument("--force-dann", action="store_true")
    p.add_argument("--resume", action="store_true", help="Resume from saved rolling or best fold checkpoint")
    p.add_argument("--device", default="auto")
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ws = Path(args.workspace_dir)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ws / out_dir

    if args.mode == "check":
        run_check(args)
        return

    if args.mode in ("preprocess", "all"):
        dfs = run_preprocess(args)
    else:
        dfs = load_manifests(out_dir)

    if args.mode in ("train", "all"):
        train_and_evaluate_variant(args.variant, dfs, args, out_dir)
    elif args.mode == "ablate":
        summary = {}
        for v in ("image_only", "text_only", "concat", "cross_attn"):
            rep = train_and_evaluate_variant(v, dfs, args, out_dir)
            summary[v] = rep["aggregate"]
        ablation_path = out_dir / "ablation_summary.json"
        with open(ablation_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved ablation summary to {ablation_path}")


if __name__ == "__main__":
    main()
