"""
Generate paper-style figures and result tables for the final VinDr-Mammo experiments.

This script DOES NOT retrain any model and DOES NOT invent metrics. It reads:
  - prepared Raw and Crop+CLAHE COCO datasets,
  - completed experiment summaries/metrics,
  - exported validation/test predictions,
then creates the paper-equivalent visual package under Google Drive.

Expected project layout (canonical):
  <project_root>/dataset/prepared_datasets/...
  <project_root>/experiments_final/<experiment_name>/...

Reference-paper mapping used by this script:
  Figure 1  -> representative VinDr-Mammo examples by target class
  Figure 2  -> Original -> crop -> CLAHE -> stored final image
  Figure 3  -> intensity histograms before/after CLAHE
  Figure 4  -> end-to-end preprocessing/detection pipeline
  Figures 5-7 -> confusion matrices for the three core completed experiments
  Figure 8  -> true-positive detection examples
  Figure 9  -> calcification false-positive / false-negative examples
  Figure 10 -> detailed raw + normalized confusion matrix of the validation-selected best model
  Figure 11 -> model/preprocessing mAP comparison

In addition, the script creates paper-style tables and supplementary figures.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import textwrap
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

try:
    import cv2
except ImportError as exc:  # pragma: no cover - Colab dependency guard
    raise ImportError(
        "OpenCV is required. In Colab run: !pip install -q opencv-python-headless"
    ) from exc


# -----------------------------------------------------------------------------
# Project constants: kept consistent with final_common.py
# -----------------------------------------------------------------------------
SEED = 42
SUBSET_NAME = "target2class_subset_v2_medium_balanced"
EXPERIMENT_ROOT_NAME = "experiments_final"
CLASS_NAMES = {1: "Mass", 2: "Suspicious Calcification"}
CLASS_COLORS = {
    1: (255, 90, 70),   # coral-red
    2: (35, 135, 255),  # blue
}
GT_COLOR = (45, 200, 80)
PRED_COLOR = (255, 70, 70)
FP_COLOR = (255, 40, 180)
FN_COLOR = (255, 170, 0)
BACKGROUND_NAME = "Background"

RUN_SPECS = [
    ("yolov8s", "raw"),
    ("fasterrcnn", "raw"),
    ("yolov8s", "crop_clahe"),
    ("fasterrcnn", "crop_clahe"),
]

LEGACY_RUN_NAMES = {
    ("yolov8s", "raw"): ["yolov8s_raw_baseline"],
    ("fasterrcnn", "raw"): ["fasterrcnn_raw_baseline"],
    ("yolov8s", "crop_clahe"): ["yolov8s_crop_clahe"],
    ("fasterrcnn", "crop_clahe"): ["fasterrcnn_crop_clahe"],
}


# -----------------------------------------------------------------------------
# Data structures
# -----------------------------------------------------------------------------
@dataclass
class RunInfo:
    model_family: str
    variant: str
    run_name: str
    title: str
    run_dir: Path
    metrics_csv: Path
    summary_json: Optional[Path]
    prediction_json: Path
    threshold: float
    validation_map5095: Optional[float]
    metrics: pd.DataFrame

    @property
    def is_crop(self) -> bool:
        return self.variant == "crop_clahe"


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------
def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_float(value, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


def experiment_name(model_family: str, variant: str) -> str:
    mapping = {
        ("yolov8s", "raw"): "yolov8s_raw_png",
        ("fasterrcnn", "raw"): "fasterrcnn_resnet50_fpn_raw_png",
        ("yolov8s", "crop_clahe"): "yolov8s_crop_clahe",
        ("fasterrcnn", "crop_clahe"): "fasterrcnn_resnet50_fpn_crop_clahe",
    }
    return mapping[(model_family, variant)]


def display_name(model_family: str, variant: str) -> str:
    model = "YOLOv8s" if model_family == "yolov8s" else "Faster R-CNN ResNet50-FPN"
    data = "Raw PNG" if variant == "raw" else "Crop+CLAHE"
    return f"{model} + {data}"


def prepared_dataset_candidates(project_root: Path, variant: str) -> List[Path]:
    base = project_root / "dataset" / "prepared_datasets"
    if variant == "raw":
        return [base / f"{SUBSET_NAME}_raw_png_2class", base / SUBSET_NAME]
    return [base / f"{SUBSET_NAME}_crop_clahe_2class"]


def find_prepared_dataset(project_root: Path, variant: str) -> Path:
    for candidate in prepared_dataset_candidates(project_root, variant):
        if (candidate / "annotations" / "instances_train.json").exists():
            return candidate
    checked = "\n".join(str(p) for p in prepared_dataset_candidates(project_root, variant))
    raise FileNotFoundError(f"Prepared {variant} dataset not found. Checked:\n{checked}")


def coco_path(dataset_dir: Path, split: str) -> Path:
    return dataset_dir / "annotations" / f"instances_{split}.json"


def run_dir_candidates(project_root: Path, model_family: str, variant: str) -> List[Path]:
    canonical = experiment_name(model_family, variant)
    names = [canonical] + LEGACY_RUN_NAMES.get((model_family, variant), [])
    candidates = []
    for root_name in [EXPERIMENT_ROOT_NAME, "runs"]:
        for name in names:
            candidates.append(project_root / root_name / name)
    return list(dict.fromkeys(candidates))


def resolve_run(project_root: Path, model_family: str, variant: str) -> Optional[RunInfo]:
    canonical_name = experiment_name(model_family, variant)
    title = display_name(model_family, variant)

    for run_dir in run_dir_candidates(project_root, model_family, variant):
        metrics_csv = first_existing([
            run_dir / "metrics" / "test_metrics.csv",
            run_dir / "test_metrics.csv",
        ])
        if metrics_csv is None:
            continue

        summary_json = first_existing([
            run_dir / "metrics" / "summary.json",
            run_dir / "summary.json",
        ])

        # Crop runs must use predictions mapped back to Raw coordinates for fair
        # common-ground-truth visualization/evaluation.
        if variant == "crop_clahe":
            prediction_json = first_existing([
                run_dir / "predictions" / "test_predictions_raw_coords.json",
                run_dir / "test_predictions_raw_coords.json",
            ])
        else:
            prediction_json = first_existing([
                run_dir / "predictions" / "test_predictions.json",
                run_dir / "test_predictions.json",
            ])
        if prediction_json is None:
            print(f"[skip] Metrics found but test predictions are missing: {run_dir}")
            continue

        metrics = pd.read_csv(metrics_csv)
        if "experiment" not in metrics.columns:
            metrics.insert(0, "experiment", canonical_name)
        if "model" not in metrics.columns:
            metrics.insert(1, "model", title)

        threshold = 0.5
        validation_map = None
        if summary_json is not None:
            summary = read_json(summary_json)
            threshold = safe_float(summary.get("confidence_threshold"), 0.5)
            validation_map = safe_float(
                summary.get("validation_coco_metrics", {}).get("mAP50-95"),
                default=np.nan,
            )
            if np.isnan(validation_map):
                validation_map = None
        elif "confidence_threshold" in metrics.columns and len(metrics):
            threshold = safe_float(metrics["confidence_threshold"].dropna().iloc[0], 0.5)

        return RunInfo(
            model_family=model_family,
            variant=variant,
            run_name=canonical_name,
            title=title,
            run_dir=run_dir,
            metrics_csv=metrics_csv,
            summary_json=summary_json,
            prediction_json=prediction_json,
            threshold=threshold,
            validation_map5095=validation_map,
            metrics=metrics,
        )
    return None


def load_runs(project_root: Path, strict: bool = False) -> List[RunInfo]:
    runs = []
    missing = []
    for model_family, variant in RUN_SPECS:
        run = resolve_run(project_root, model_family, variant)
        if run is None:
            missing.append(experiment_name(model_family, variant))
        else:
            runs.append(run)
    if strict and missing:
        raise FileNotFoundError("Missing completed runs:\n" + "\n".join(missing))
    if not runs:
        raise FileNotFoundError(
            f"No completed experiment outputs were found under {project_root / EXPERIMENT_ROOT_NAME} or {project_root / 'runs'}"
        )
    if missing:
        print("[info] Missing/unfinished runs (visuals will use available runs):")
        for name in missing:
            print(f"  - {name}")
    return runs


def metric_row(run: RunInfo, class_name: str) -> pd.Series:
    sub = run.metrics[run.metrics["class"].astype(str) == class_name]
    if sub.empty:
        raise KeyError(f"{run.title}: metric row not found for class={class_name}")
    return sub.iloc[0]


def choose_best_run(runs: Sequence[RunInfo]) -> Tuple[RunInfo, str]:
    with_val = [run for run in runs if run.validation_map5095 is not None]
    if with_val:
        return max(with_val, key=lambda r: float(r.validation_map5095)), "validation mAP50-95"

    warnings.warn(
        "No validation mAP50-95 was found. Falling back to test mAP50-95 only for visualization selection.",
        RuntimeWarning,
    )
    return max(runs, key=lambda r: safe_float(metric_row(r, "all").get("mAP50-95"))), "test mAP50-95 fallback"


def identity_of_image(info: dict) -> str:
    return str(info.get("original_image_id") or Path(info["file_name"]).stem)


def image_path(dataset_dir: Path, info: dict) -> Path:
    path = dataset_dir / info["file_name"]
    if path.exists():
        return path
    # Defensive fallback for COCO files that store only the basename.
    for split in ("train", "val", "test"):
        candidate = dataset_dir / "images" / split / Path(info["file_name"]).name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Image not found for COCO entry: {info['file_name']}")


def get_font(size: int = 20):
    for candidate in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def xywh_to_xyxy(box: Sequence[float]) -> List[float]:
    x, y, w, h = [float(v) for v in box]
    return [x, y, x + w, y + h]


def box_iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def annotations_by_image(coco: dict) -> Dict[int, List[dict]]:
    out: Dict[int, List[dict]] = {}
    for ann in coco.get("annotations", []):
        out.setdefault(int(ann["image_id"]), []).append(ann)
    return out


def predictions_by_image(predictions: Sequence[dict], threshold: float = 0.0) -> Dict[int, List[dict]]:
    out: Dict[int, List[dict]] = {}
    for pred in predictions:
        if safe_float(pred.get("score")) < threshold:
            continue
        out.setdefault(int(pred["image_id"]), []).append(pred)
    for image_id in out:
        out[image_id].sort(key=lambda p: safe_float(p.get("score")), reverse=True)
    return out


def spatial_match(
    gt_anns: Sequence[dict],
    predictions: Sequence[dict],
    iou_threshold: float = 0.5,
    class_sensitive: bool = False,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """Greedy score-ordered matching, compatible with final_common.py logic."""
    preds = sorted(enumerate(predictions), key=lambda item: safe_float(item[1].get("score")), reverse=True)
    matched_gt = set()
    matches: List[Tuple[int, int, float]] = []
    unmatched_pred: List[int] = []

    for original_pred_idx, pred in preds:
        best_iou = -1.0
        best_gt_idx = -1
        for gt_idx, gt in enumerate(gt_anns):
            if gt_idx in matched_gt:
                continue
            if class_sensitive and int(gt["category_id"]) != int(pred["category_id"]):
                continue
            iou = box_iou_xywh(gt["bbox"], pred["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_gt_idx)
            matches.append((best_gt_idx, original_pred_idx, float(best_iou)))
        else:
            unmatched_pred.append(original_pred_idx)

    unmatched_gt = [idx for idx in range(len(gt_anns)) if idx not in matched_gt]
    return matches, unmatched_gt, unmatched_pred


def compute_confusion_matrix(
    coco: dict,
    predictions: Sequence[dict],
    confidence: float,
    iou_threshold: float = 0.5,
) -> np.ndarray:
    labels = [0] + sorted(CLASS_NAMES)
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    anns_by_image = annotations_by_image(coco)
    preds_by_image = predictions_by_image(predictions, confidence)

    for image in coco.get("images", []):
        image_id = int(image["id"])
        gt_anns = anns_by_image.get(image_id, [])
        preds = preds_by_image.get(image_id, [])
        matches, unmatched_gt, unmatched_pred = spatial_match(
            gt_anns, preds, iou_threshold=iou_threshold, class_sensitive=False
        )
        for gt_idx, pred_idx, _ in matches:
            gt_label = int(gt_anns[gt_idx]["category_id"])
            pred_label = int(preds[pred_idx]["category_id"])
            cm[labels.index(gt_label), labels.index(pred_label)] += 1
        for gt_idx in unmatched_gt:
            gt_label = int(gt_anns[gt_idx]["category_id"])
            cm[labels.index(gt_label), 0] += 1
        for pred_idx in unmatched_pred:
            pred_label = int(preds[pred_idx]["category_id"])
            cm[0, labels.index(pred_label)] += 1
    return cm


def save_figure(fig: plt.Figure, base_path: Path, dpi: int = 300) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(base_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base_path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def normalized_rows(matrix: np.ndarray) -> np.ndarray:
    denom = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, denom, out=np.zeros_like(matrix, dtype=float), where=denom != 0)


def plot_cm_on_axis(ax, matrix: np.ndarray, title: str, normalized: bool = False) -> None:
    labels = [BACKGROUND_NAME] + [CLASS_NAMES[cid] for cid in sorted(CLASS_NAMES)]
    values = normalized_rows(matrix) if normalized else matrix
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=(1 if normalized else None))
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Ground-truth class")
    ax.set_title(title)
    threshold = (values.max() / 2.0) if values.size and values.max() > 0 else 0
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            text = f"{value:.2f}" if normalized else str(int(value))
            ax.text(
                col,
                row,
                text,
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=10,
            )
    return image


def draw_boxes_pil(
    image: Image.Image,
    gt_anns: Sequence[dict] = (),
    predictions: Sequence[dict] = (),
    title: Optional[str] = None,
    highlight_gt: Optional[Sequence[int]] = None,
    highlight_pred: Optional[Sequence[int]] = None,
    show_scores: bool = True,
) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font_size = max(14, min(28, canvas.width // 45))
    font = get_font(font_size)
    small_font = get_font(max(12, font_size - 3))
    line_width = max(3, canvas.width // 350)
    highlight_gt = set(highlight_gt or [])
    highlight_pred = set(highlight_pred or [])

    if title:
        band_h = font_size + 14
        draw.rectangle((0, 0, canvas.width, band_h), fill=(0, 0, 0))
        draw.text((8, 6), title, fill=(255, 255, 255), font=font)

    for idx, ann in enumerate(gt_anns):
        x, y, w, h = [float(v) for v in ann["bbox"]]
        color = FN_COLOR if idx in highlight_gt else GT_COLOR
        draw.rectangle((x, y, x + w, y + h), outline=color, width=line_width)
        label = "GT " + CLASS_NAMES.get(int(ann["category_id"]), str(ann["category_id"]))
        if idx in highlight_gt:
            label = "MISSED " + label
        draw.text((x, max(font_size + 14, y - font_size)), label, fill=color, font=small_font)

    for idx, pred in enumerate(predictions):
        x, y, w, h = [float(v) for v in pred["bbox"]]
        color = FP_COLOR if idx in highlight_pred else PRED_COLOR
        draw.rectangle((x, y, x + w, y + h), outline=color, width=line_width)
        label = "Pred " + CLASS_NAMES.get(int(pred["category_id"]), str(pred["category_id"]))
        if show_scores:
            label += f" {safe_float(pred.get('score')):.2f}"
        if idx in highlight_pred:
            label = "FP " + label
        draw.text((x, min(canvas.height - font_size - 2, y + h + 2)), label, fill=color, font=small_font)
    return canvas


def image_to_uint8_gray(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image.convert("L"))
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32)
    min_v, max_v = float(arr.min()), float(arr.max())
    if max_v <= min_v:
        return np.zeros_like(arr, dtype=np.uint8)
    return np.clip((arr - min_v) / (max_v - min_v) * 255.0, 0, 255).astype(np.uint8)


def clahe_image(image: Image.Image, clip_limit: float = 2.0, grid_size: int = 8) -> Image.Image:
    gray = image_to_uint8_gray(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    enhanced = clahe.apply(gray)
    return Image.fromarray(enhanced, mode="L")


def detect_breast_crop_fallback(image: Image.Image) -> Tuple[int, int, int, int]:
    """Fallback crop if the transform log cannot be resolved."""
    gray = image_to_uint8_gray(image)
    # Keep pixels above a conservative low threshold; largest contour is breast.
    _, mask = cv2.threshold(gray, 8, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, image.width, image.height
    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    pad_x = max(10, int(0.02 * image.width))
    pad_y = max(10, int(0.02 * image.height))
    return (
        max(0, x - pad_x),
        max(0, y - pad_y),
        min(image.width, x + w + pad_x),
        min(image.height, y + h + pad_y),
    )


def load_transform_log(crop_dir: Path) -> Optional[pd.DataFrame]:
    candidates = [
        crop_dir / "logs" / "crop_clahe_transform_log.csv",
        crop_dir / "crop_clahe_transform_log.csv",
    ]
    path = first_existing(candidates)
    if path is None:
        return None
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def crop_bounds_from_log(
    transform_df: Optional[pd.DataFrame],
    identity: str,
    split: str,
    raw_image: Image.Image,
    final_crop_image: Optional[Image.Image],
) -> Tuple[int, int, int, int]:
    if transform_df is None:
        return detect_breast_crop_fallback(raw_image)

    id_columns = [c for c in ["image_id", "original_image_id", "sop_instance_uid"] if c in transform_df.columns]
    if not id_columns:
        return detect_breast_crop_fallback(raw_image)

    subset = transform_df
    if "split" in subset.columns:
        subset = subset[subset["split"].astype(str) == str(split)]
    mask = pd.Series(False, index=subset.index)
    for column in id_columns:
        mask = mask | (subset[column].astype(str) == str(identity))
    subset = subset[mask]
    if subset.empty:
        return detect_breast_crop_fallback(raw_image)

    row = subset.iloc[0]
    x1 = int(round(safe_float(row.get("crop_x1"), 0)))
    y1 = int(round(safe_float(row.get("crop_y1"), 0)))

    if "crop_x2" in row.index and not pd.isna(row.get("crop_x2")):
        x2 = int(round(safe_float(row.get("crop_x2"), raw_image.width)))
    elif final_crop_image is not None:
        x2 = x1 + final_crop_image.width
    else:
        x2 = raw_image.width

    if "crop_y2" in row.index and not pd.isna(row.get("crop_y2")):
        y2 = int(round(safe_float(row.get("crop_y2"), raw_image.height)))
    elif final_crop_image is not None:
        y2 = y1 + final_crop_image.height
    else:
        y2 = raw_image.height

    x1 = max(0, min(raw_image.width - 1, x1))
    y1 = max(0, min(raw_image.height - 1, y1))
    x2 = max(x1 + 1, min(raw_image.width, x2))
    y2 = max(y1 + 1, min(raw_image.height, y2))
    return x1, y1, x2, y2


def find_matching_image_info(coco: dict, identity: str) -> Optional[dict]:
    for info in coco.get("images", []):
        if identity_of_image(info) == str(identity):
            return info
    return None


def resolve_view(info: dict) -> str:
    candidate_keys = [
        "view_position", "view", "image_view", "view_code", "ViewPosition",
        "projection", "projection_type",
    ]
    for key in candidate_keys:
        value = info.get(key)
        if value:
            text = str(value).upper()
            if "MLO" in text:
                return "MLO"
            if "CC" in text:
                return "CC"
            return str(value)
    name = Path(info.get("file_name", "")).stem.upper()
    if "MLO" in name:
        return "MLO"
    if "CC" in name:
        return "CC"
    return "View unspecified"


# -----------------------------------------------------------------------------
# Table helpers
# -----------------------------------------------------------------------------
def format_dataframe(df: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    formatted = df.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(
                lambda x: "" if pd.isna(x) else f"{float(x):.{digits}f}"
            )
    return formatted


def save_table(
    df: pd.DataFrame,
    title: str,
    csv_path: Path,
    image_base: Path,
    note: Optional[str] = None,
    digits: int = 4,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    shown = format_dataframe(df, digits=digits)

    nrows, ncols = shown.shape
    width = max(9.0, min(24.0, 1.5 * ncols + 3.0))
    height = max(2.6, min(18.0, 0.48 * (nrows + 3)))
    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis("off")
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.98)
    table = ax.table(
        cellText=shown.values,
        colLabels=shown.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(max(7, min(10, 13 - 0.25 * ncols)))
    table.scale(1, 1.35)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor("#1F4E78")
        elif row % 2 == 0:
            cell.set_facecolor("#EEF4F8")
    if note:
        fig.text(0.5, 0.02, textwrap.fill(note, 150), ha="center", va="bottom", fontsize=8)
    save_figure(fig, image_base)


def build_dataset_summary(raw_dir: Path) -> pd.DataFrame:
    rows = []
    for split in ["train", "val", "test"]:
        coco = read_json(coco_path(raw_dir, split))
        anns_by_image = annotations_by_image(coco)
        class_counts = {name: 0 for name in CLASS_NAMES.values()}
        positive = 0
        for info in coco.get("images", []):
            anns = anns_by_image.get(int(info["id"]), [])
            if anns:
                positive += 1
            for ann in anns:
                class_counts[CLASS_NAMES[int(ann["category_id"])]] += 1
        images = len(coco.get("images", []))
        rows.append(
            {
                "Split": split.capitalize(),
                "Images": images,
                "Positive images": positive,
                "Negative images": images - positive,
                "Mass boxes": class_counts["Mass"],
                "Calcification boxes": class_counts["Suspicious Calcification"],
                "Total boxes": sum(class_counts.values()),
            }
        )
    total = {"Split": "Total"}
    for column in rows[0]:
        if column != "Split":
            total[column] = sum(int(row[column]) for row in rows)
    rows.append(total)
    return pd.DataFrame(rows)


def build_experiment_configuration(runs: Sequence[RunInfo]) -> pd.DataFrame:
    rows = []
    for run in runs:
        if run.model_family == "yolov8s":
            input_size = "640 × 640 letterbox"
            optimizer = "Ultralytics default"
            epochs = "100"
            patience = "20"
            batch = "Run argument"
            augmentation = "H-flip, ±5° rotation, 5% translation, 0.9–1.1 scale"
        else:
            input_size = "Aspect-ratio preserved; min 800, max 1333"
            optimizer = "SGD, lr=0.005, momentum=0.9, wd=0.0005"
            epochs = "50"
            patience = "10"
            batch = "2"
            augmentation = "H-flip, ±5° affine, 5% translation, 0.9–1.1 scale"
        rows.append(
            {
                "Experiment": run.title,
                "Input": input_size,
                "Epochs": epochs,
                "Patience": patience,
                "Batch": batch,
                "Optimizer": optimizer,
                "Augmentation": augmentation,
                "Checkpoint selection": "Validation mAP50-95",
                "Confidence selection": "Validation macro F1",
            }
        )
    return pd.DataFrame(rows)


def build_all_metric_table(runs: Sequence[RunInfo]) -> pd.DataFrame:
    rows = []
    for run in runs:
        overall = metric_row(run, "all")
        macro = metric_row(run, "macro")
        rows.append(
            {
                "Experiment": run.title,
                "mAP50-95": safe_float(overall.get("mAP50-95")),
                "mAP50": safe_float(overall.get("mAP50")),
                "AP75": safe_float(overall.get("AP75")),
                "AP small": safe_float(overall.get("AP_small")),
                "AP medium": safe_float(overall.get("AP_medium")),
                "AP large": safe_float(overall.get("AP_large")),
                "Macro P": safe_float(macro.get("precision")),
                "Macro R": safe_float(macro.get("recall")),
                "Macro F1": safe_float(macro.get("f1")),
                "Micro P": safe_float(overall.get("precision")),
                "Micro R": safe_float(overall.get("recall")),
                "Micro F1": safe_float(overall.get("f1")),
                "Threshold": run.threshold,
            }
        )
    return pd.DataFrame(rows).sort_values("mAP50-95", ascending=False).reset_index(drop=True)


def build_per_class_table(run: RunInfo) -> pd.DataFrame:
    rows = []
    for class_name in CLASS_NAMES.values():
        row = metric_row(run, class_name)
        rows.append(
            {
                "Class": class_name,
                "Precision": safe_float(row.get("precision")),
                "Recall": safe_float(row.get("recall")),
                "F1": safe_float(row.get("f1")),
                "mAP50-95": safe_float(row.get("mAP50-95")),
                "mAP50": safe_float(row.get("mAP50")),
                "AP75": safe_float(row.get("AP75")),
                "AP small": safe_float(row.get("AP_small")),
                "AP medium": safe_float(row.get("AP_medium")),
                "AP large": safe_float(row.get("AP_large")),
            }
        )
    return pd.DataFrame(rows)


def build_computational_table(runs: Sequence[RunInfo]) -> pd.DataFrame:
    rows = []
    for run in runs:
        overall = metric_row(run, "all")
        rows.append(
            {
                "Experiment": run.title,
                "Mean latency (ms)": safe_float(overall.get("model_latency_mean_ms")),
                "Median latency (ms)": safe_float(overall.get("model_latency_median_ms")),
                "P95 latency (ms)": safe_float(overall.get("model_latency_p95_ms")),
                "End-to-end FPS": safe_float(overall.get("end_to_end_fps", overall.get("fps"))),
                "Peak GPU memory (MB)": safe_float(overall.get("gpu_peak_memory_mb")),
            }
        )
    return pd.DataFrame(rows).sort_values("Mean latency (ms)").reset_index(drop=True)


def build_preprocessing_comparison(runs: Sequence[RunInfo]) -> pd.DataFrame:
    lookup = {(run.model_family, run.variant): run for run in runs}
    rows = []
    for family in ["yolov8s", "fasterrcnn"]:
        raw = lookup.get((family, "raw"))
        crop = lookup.get((family, "crop_clahe"))
        if raw is None or crop is None:
            continue
        raw_all = metric_row(raw, "all")
        crop_all = metric_row(crop, "all")
        raw_macro = metric_row(raw, "macro")
        crop_macro = metric_row(crop, "macro")
        model_name = "YOLOv8s" if family == "yolov8s" else "Faster R-CNN ResNet50-FPN"
        for metric, raw_value, crop_value in [
            ("mAP50-95", safe_float(raw_all.get("mAP50-95")), safe_float(crop_all.get("mAP50-95"))),
            ("mAP50", safe_float(raw_all.get("mAP50")), safe_float(crop_all.get("mAP50"))),
            ("AP75", safe_float(raw_all.get("AP75")), safe_float(crop_all.get("AP75"))),
            ("Macro F1", safe_float(raw_macro.get("f1")), safe_float(crop_macro.get("f1"))),
            ("End-to-end FPS", safe_float(raw_all.get("end_to_end_fps")), safe_float(crop_all.get("end_to_end_fps"))),
        ]:
            relative = ((crop_value - raw_value) / raw_value * 100.0) if raw_value != 0 else np.nan
            rows.append(
                {
                    "Architecture": model_name,
                    "Metric": metric,
                    "Raw": raw_value,
                    "Crop+CLAHE": crop_value,
                    "Absolute change": crop_value - raw_value,
                    "Relative change (%)": relative,
                }
            )
    return pd.DataFrame(rows)


def build_efficiency_tradeoff(runs: Sequence[RunInfo]) -> pd.DataFrame:
    rows = []
    for run in runs:
        overall = metric_row(run, "all")
        rows.append(
            {
                "Experiment": run.title,
                "mAP50-95": safe_float(overall.get("mAP50-95")),
                "mAP50": safe_float(overall.get("mAP50")),
                "Macro F1": safe_float(metric_row(run, "macro").get("f1")),
                "Mean latency (ms)": safe_float(overall.get("model_latency_mean_ms")),
                "End-to-end FPS": safe_float(overall.get("end_to_end_fps")),
                "GPU memory (MB)": safe_float(overall.get("gpu_peak_memory_mb")),
            }
        )
    return pd.DataFrame(rows)


def build_literature_context(best_run: RunInfo) -> pd.DataFrame:
    best_all = metric_row(best_run, "all")
    best_macro = metric_row(best_run, "macro")
    rows = [
        ["Al-Antari et al.", 2020, "INbreast", "YOLOv3", "F1", 0.988, "Detection; different protocol"],
        ["Su et al.", 2022, "CBIS-DDSM", "YOLO-LOGO", "mAP", 0.650, "Different dataset/protocol"],
        ["Ribeiro et al.", 2022, "CBIS-DDSM", "YOLOv5", "mAP", 0.694, "Different dataset/protocol"],
        ["Karaca Aydemir et al.", 2025, "INbreast", "YOLOv5-CAD", "mAP", 0.843, "Transfer-learning setup"],
        ["Cao et al.", 2024, "INbreast", "YOLOv8 + TL", "mAP50", 0.873, "Different dataset/protocol"],
        ["Abdikenov et al.", 2025, "VinDr-Mammo", "YOLOv12-L", "mAP50", 0.590, "Paper's full-dataset protocol"],
        [
            "Current project",
            2026,
            "VinDr-Mammo selected 2-class subset",
            best_run.title,
            "mAP50-95",
            safe_float(best_all.get("mAP50-95")),
            "Study-level split; direct numerical comparison is not valid",
        ],
        [
            "Current project",
            2026,
            "VinDr-Mammo selected 2-class subset",
            best_run.title,
            "Macro F1",
            safe_float(best_macro.get("f1")),
            "Validation-selected operating threshold",
        ],
    ]
    return pd.DataFrame(rows, columns=["Study", "Year", "Dataset", "Method", "Metric", "Value", "Comparison note"])


# -----------------------------------------------------------------------------
# Figure-selection helpers
# -----------------------------------------------------------------------------
def select_representative_images(coco: dict, count_per_class: int = 2) -> List[Tuple[dict, List[dict]]]:
    anns_by_image = annotations_by_image(coco)
    image_by_id = {int(info["id"]): info for info in coco.get("images", [])}
    selected: List[Tuple[dict, List[dict]]] = []
    used_ids = set()

    for class_id in sorted(CLASS_NAMES):
        candidates = []
        for image_id, anns in anns_by_image.items():
            class_anns = [ann for ann in anns if int(ann["category_id"]) == class_id]
            if not class_anns:
                continue
            area = sum(float(ann.get("area", ann["bbox"][2] * ann["bbox"][3])) for ann in class_anns)
            view = resolve_view(image_by_id[image_id])
            candidates.append((image_by_id[image_id], anns, area, view))

        # Try to include one CC and one MLO; otherwise use area-diverse examples.
        view_order = ["CC", "MLO"]
        for view in view_order:
            view_candidates = [item for item in candidates if item[3] == view and int(item[0]["id"]) not in used_ids]
            if view_candidates and sum(1 for info, _ in selected if any(int(a["category_id"]) == class_id for a in _)) < count_per_class:
                item = sorted(view_candidates, key=lambda x: x[2], reverse=True)[0]
                selected.append((item[0], item[1]))
                used_ids.add(int(item[0]["id"]))

        remaining_needed = count_per_class - sum(
            1 for info, anns in selected if any(int(a["category_id"]) == class_id for a in anns)
        )
        remaining = [item for item in sorted(candidates, key=lambda x: x[2], reverse=True) if int(item[0]["id"]) not in used_ids]
        for item in remaining[:remaining_needed]:
            selected.append((item[0], item[1]))
            used_ids.add(int(item[0]["id"]))

    return selected[: count_per_class * len(CLASS_NAMES)]


def collect_true_positive_examples(
    coco: dict,
    predictions: Sequence[dict],
    threshold: float,
    max_examples: int,
    iou_threshold: float,
) -> List[dict]:
    anns_by_image = annotations_by_image(coco)
    preds_by_image = predictions_by_image(predictions, threshold)
    image_by_id = {int(info["id"]): info for info in coco.get("images", [])}
    candidates = []
    for image_id, gt_anns in anns_by_image.items():
        preds = preds_by_image.get(image_id, [])
        matches, _, _ = spatial_match(gt_anns, preds, iou_threshold=iou_threshold, class_sensitive=True)
        for gt_idx, pred_idx, iou in matches:
            pred = preds[pred_idx]
            score = safe_float(pred.get("score"))
            candidates.append(
                {
                    "image": image_by_id[image_id],
                    "gt_anns": gt_anns,
                    "preds": preds,
                    "matched_gt": gt_idx,
                    "matched_pred": pred_idx,
                    "iou": iou,
                    "score": score,
                    "rank": score + iou,
                }
            )
    # Keep at most one match per image to increase visual diversity.
    candidates.sort(key=lambda item: item["rank"], reverse=True)
    selected = []
    used_images = set()
    class_counts = {cid: 0 for cid in CLASS_NAMES}
    for item in candidates:
        image_id = int(item["image"]["id"])
        class_id = int(item["gt_anns"][item["matched_gt"]]["category_id"])
        if image_id in used_images:
            continue
        # First pass naturally balances because each class is capped.
        if class_counts[class_id] >= math.ceil(max_examples / len(CLASS_NAMES)):
            continue
        selected.append(item)
        used_images.add(image_id)
        class_counts[class_id] += 1
        if len(selected) >= max_examples:
            break
    if len(selected) < max_examples:
        for item in candidates:
            image_id = int(item["image"]["id"])
            if image_id in used_images:
                continue
            selected.append(item)
            used_images.add(image_id)
            if len(selected) >= max_examples:
                break
    return selected


def collect_calcification_errors(
    coco: dict,
    predictions: Sequence[dict],
    threshold: float,
    max_each: int,
    iou_threshold: float,
) -> Tuple[List[dict], List[dict]]:
    calc_id = 2
    anns_by_image = annotations_by_image(coco)
    preds_by_image = predictions_by_image(predictions, threshold)
    image_by_id = {int(info["id"]): info for info in coco.get("images", [])}
    fp_candidates = []
    fn_candidates = []

    for image_id, info in image_by_id.items():
        all_gt = anns_by_image.get(image_id, [])
        all_preds = preds_by_image.get(image_id, [])
        gt_calc = [ann for ann in all_gt if int(ann["category_id"]) == calc_id]
        pred_calc = [pred for pred in all_preds if int(pred["category_id"]) == calc_id]
        _, unmatched_gt, unmatched_pred = spatial_match(
            gt_calc, pred_calc, iou_threshold=iou_threshold, class_sensitive=True
        )
        if unmatched_pred:
            highest = max(unmatched_pred, key=lambda idx: safe_float(pred_calc[idx].get("score")))
            fp_candidates.append(
                {
                    "image": info,
                    "all_gt": all_gt,
                    "all_preds": all_preds,
                    "error_pred": pred_calc[highest],
                    "rank": safe_float(pred_calc[highest].get("score")),
                }
            )
        if unmatched_gt:
            largest = max(unmatched_gt, key=lambda idx: float(gt_calc[idx]["bbox"][2] * gt_calc[idx]["bbox"][3]))
            area = float(gt_calc[largest]["bbox"][2] * gt_calc[largest]["bbox"][3])
            fn_candidates.append(
                {
                    "image": info,
                    "all_gt": all_gt,
                    "all_preds": all_preds,
                    "error_gt": gt_calc[largest],
                    "rank": area,
                }
            )

    fp_candidates.sort(key=lambda item: item["rank"], reverse=True)
    fn_candidates.sort(key=lambda item: item["rank"], reverse=True)
    return fp_candidates[:max_each], fn_candidates[:max_each]


# -----------------------------------------------------------------------------
# Paper-equivalent figures
# -----------------------------------------------------------------------------
def figure_01_dataset_examples(raw_dir: Path, test_coco: dict, output_base: Path) -> Optional[str]:
    examples = select_representative_images(test_coco, count_per_class=2)
    if not examples:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10, 13))
    axes = np.asarray(axes).reshape(-1)
    for ax, (info, anns) in zip(axes, examples):
        image = Image.open(image_path(raw_dir, info)).convert("RGB")
        rendered = draw_boxes_pil(image, gt_anns=anns, title=None, show_scores=False)
        classes = sorted({CLASS_NAMES[int(ann["category_id"])] for ann in anns})
        ax.imshow(rendered)
        ax.set_title(f"{', '.join(classes)} — {resolve_view(info)}", fontsize=11)
        ax.axis("off")
    for ax in axes[len(examples):]:
        ax.axis("off")
    fig.suptitle("Figure 1. Representative VinDr-Mammo Test Images and Ground-Truth Lesions", fontsize=15)
    fig.text(0.5, 0.01, "Green boxes indicate ground-truth annotations.", ha="center", fontsize=9)
    save_figure(fig, output_base)
    return identity_of_image(examples[0][0])


def resolve_preprocessing_example(
    raw_dir: Path,
    crop_dir: Path,
    identity: Optional[str],
    preferred_split: str = "test",
) -> Tuple[str, str, Image.Image, Image.Image, Image.Image, Image.Image]:
    transform_df = load_transform_log(crop_dir)
    split_order = [preferred_split, "val", "train"]
    for split in split_order:
        raw_coco = read_json(coco_path(raw_dir, split))
        crop_coco = read_json(coco_path(crop_dir, split))
        raw_candidates = raw_coco.get("images", [])
        identities = [identity] if identity is not None else []
        identities += [identity_of_image(info) for info in raw_candidates]
        seen = set()
        for candidate_identity in identities:
            if candidate_identity in seen:
                continue
            seen.add(candidate_identity)
            raw_info = find_matching_image_info(raw_coco, candidate_identity)
            crop_info = find_matching_image_info(crop_coco, candidate_identity)
            if raw_info is None or crop_info is None:
                continue
            raw_image = Image.open(image_path(raw_dir, raw_info)).convert("L")
            final_image = Image.open(image_path(crop_dir, crop_info)).convert("L")
            bounds = crop_bounds_from_log(transform_df, candidate_identity, split, raw_image, final_image)
            crop_only = raw_image.crop(bounds)
            enhanced = clahe_image(crop_only)
            return candidate_identity, split, raw_image, crop_only, enhanced, final_image
    raise RuntimeError("Could not resolve a matching Raw/Crop+CLAHE image for preprocessing figures.")


def figure_02_preprocessing_pipeline(
    raw_image: Image.Image,
    crop_only: Image.Image,
    enhanced: Image.Image,
    final_image: Image.Image,
    output_base: Path,
) -> None:
    panels = [raw_image, crop_only, enhanced, final_image]
    titles = [
        "Original mammogram",
        "Breast-region crop",
        "CLAHE enhancement",
        "Stored final Crop+CLAHE image",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 6))
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel, cmap="gray")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    for left, right in zip(axes[:-1], axes[1:]):
        start = left.get_position().x1
        end = right.get_position().x0
        y = (left.get_position().y0 + left.get_position().y1) / 2
        arrow = FancyArrowPatch(
            (start + 0.005, y),
            (end - 0.005, y),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=1.5,
        )
        fig.patches.append(arrow)
    fig.suptitle("Figure 2. Mammogram Preprocessing Pipeline", fontsize=15)
    save_figure(fig, output_base)


def figure_03_histograms(crop_only: Image.Image, final_image: Image.Image, output_base: Path) -> None:
    before = image_to_uint8_gray(crop_only).ravel()
    after = image_to_uint8_gray(final_image).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(before, bins=256, range=(0, 255), density=False)
    axes[0].set_title("Before CLAHE")
    axes[1].hist(after, bins=256, range=(0, 255), density=False)
    axes[1].set_title("After CLAHE")
    for ax in axes:
        ax.set_xlabel("Pixel intensity")
        ax.set_ylabel("Frequency")
        ax.grid(alpha=0.2)
    fig.suptitle("Figure 3. Pixel-Intensity Distribution Before and After CLAHE", fontsize=15)
    save_figure(fig, output_base)


def figure_04_overall_pipeline(
    raw_dir: Path,
    crop_dir: Path,
    test_coco: dict,
    best_run: RunInfo,
    predictions: Sequence[dict],
    example_identity: str,
    final_crop_image: Image.Image,
    output_base: Path,
) -> None:
    raw_info = find_matching_image_info(test_coco, example_identity)
    if raw_info is None:
        raw_info = test_coco["images"][0]
        example_identity = identity_of_image(raw_info)
    raw_image = Image.open(image_path(raw_dir, raw_info)).convert("RGB")
    image_id = int(raw_info["id"])
    all_preds = [p for p in predictions if int(p["image_id"]) == image_id]
    low_preds = [p for p in all_preds if safe_float(p.get("score")) >= 0.01][:30]
    final_preds = [p for p in all_preds if safe_float(p.get("score")) >= best_run.threshold][:20]
    raw_pred_panel = draw_boxes_pil(raw_image, predictions=low_preds, title=None)
    final_panel = draw_boxes_pil(raw_image, predictions=final_preds, title=None)

    fig = plt.figure(figsize=(17, 5.7))
    grid = fig.add_gridspec(1, 5, width_ratios=[1.2, 1.2, 0.8, 1.2, 1.2], wspace=0.35)
    axes = [fig.add_subplot(grid[0, idx]) for idx in range(5)]
    axes[0].imshow(raw_image, cmap="gray")
    axes[0].set_title("Input mammogram")
    axes[1].imshow(final_crop_image, cmap="gray")
    axes[1].set_title("Crop+CLAHE")
    axes[2].axis("off")
    box = FancyBboxPatch(
        (0.05, 0.25), 0.90, 0.50,
        boxstyle="round,pad=0.04",
        linewidth=1.8,
        facecolor="#E7F0F7",
        edgecolor="#1F4E78",
        transform=axes[2].transAxes,
    )
    axes[2].add_patch(box)
    axes[2].text(
        0.5, 0.5,
        textwrap.fill(best_run.title, 18),
        ha="center", va="center", fontsize=11, fontweight="bold",
        transform=axes[2].transAxes,
    )
    axes[2].set_title("Detection model")
    axes[3].imshow(raw_pred_panel)
    axes[3].set_title("Low-threshold candidates")
    axes[4].imshow(final_panel)
    axes[4].set_title(f"Final output (conf ≥ {best_run.threshold:.2f})")
    for ax in [axes[0], axes[1], axes[3], axes[4]]:
        ax.axis("off")
    for left, right in zip(axes[:-1], axes[1:]):
        p1, p2 = left.get_position(), right.get_position()
        arrow = FancyArrowPatch(
            (p1.x1 + 0.005, (p1.y0 + p1.y1) / 2),
            (p2.x0 - 0.005, (p2.y0 + p2.y1) / 2),
            transform=fig.transFigure,
            arrowstyle="-|>", mutation_scale=15, linewidth=1.5,
        )
        fig.patches.append(arrow)
    fig.suptitle("Figure 4. End-to-End Mammogram Lesion-Detection Workflow", fontsize=15)
    save_figure(fig, output_base)


def save_single_confusion_figure(
    matrix: np.ndarray,
    run: RunInfo,
    figure_number: int,
    output_base: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    image = plot_cm_on_axis(
        ax,
        matrix,
        f"Figure {figure_number}. {run.title}\nTest confusion matrix (IoU ≥ 0.50, conf ≥ {run.threshold:.2f})",
        normalized=False,
    )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    save_figure(fig, output_base)


def figure_08_correct_detections(
    raw_dir: Path,
    coco: dict,
    predictions: Sequence[dict],
    run: RunInfo,
    output_base: Path,
    max_examples: int,
    iou_threshold: float,
) -> Optional[str]:
    examples = collect_true_positive_examples(coco, predictions, run.threshold, max_examples, iou_threshold)
    if not examples:
        print("[warn] No true-positive examples found for Figure 8.")
        return None
    cols = min(3, len(examples))
    rows = math.ceil(len(examples) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 6.2 * rows))
    axes = np.atleast_1d(axes).reshape(-1)
    for ax, item in zip(axes, examples):
        info = item["image"]
        image = Image.open(image_path(raw_dir, info)).convert("RGB")
        gt = [item["gt_anns"][item["matched_gt"]]]
        pred = [item["preds"][item["matched_pred"]]]
        rendered = draw_boxes_pil(image, gt_anns=gt, predictions=pred)
        cls = CLASS_NAMES[int(gt[0]["category_id"])]
        ax.imshow(rendered)
        ax.set_title(f"{cls}: score={item['score']:.2f}, IoU={item['iou']:.2f}", fontsize=10)
        ax.axis("off")
    for ax in axes[len(examples):]:
        ax.axis("off")
    fig.suptitle(f"Figure 8. Correct Lesion Localizations — {run.title}", fontsize=15)
    fig.text(0.5, 0.01, "Green: ground truth; red: model prediction.", ha="center", fontsize=9)
    save_figure(fig, output_base)
    return identity_of_image(examples[0]["image"])


def figure_09_calcification_errors(
    raw_dir: Path,
    coco: dict,
    predictions: Sequence[dict],
    run: RunInfo,
    output_base: Path,
    max_each: int,
    iou_threshold: float,
) -> None:
    fps, fns = collect_calcification_errors(coco, predictions, run.threshold, max_each, iou_threshold)
    examples = [("False positive", item) for item in fps] + [("False negative", item) for item in fns]
    if not examples:
        print("[warn] No calcification FP/FN examples found for Figure 9.")
        return
    cols = max(max_each, 1)
    rows = 2
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 12))
    axes = np.atleast_2d(axes)
    for row_idx, label in enumerate(["False positive", "False negative"]):
        row_examples = fps if label == "False positive" else fns
        for col_idx in range(cols):
            ax = axes[row_idx, col_idx]
            if col_idx >= len(row_examples):
                ax.axis("off")
                continue
            item = row_examples[col_idx]
            info = item["image"]
            image = Image.open(image_path(raw_dir, info)).convert("RGB")
            all_gt = item["all_gt"]
            all_preds = item["all_preds"]
            if label == "False positive":
                target_pred = item["error_pred"]
                highlight_pred = [idx for idx, p in enumerate(all_preds) if p is target_pred]
                rendered = draw_boxes_pil(
                    image,
                    gt_anns=all_gt,
                    predictions=all_preds,
                    highlight_pred=highlight_pred,
                )
                subtitle = f"FP score={safe_float(target_pred.get('score')):.2f}"
            else:
                target_gt = item["error_gt"]
                highlight_gt = [idx for idx, g in enumerate(all_gt) if g is target_gt]
                rendered = draw_boxes_pil(
                    image,
                    gt_anns=all_gt,
                    predictions=all_preds,
                    highlight_gt=highlight_gt,
                )
                subtitle = "Missed calcification annotation"
            ax.imshow(rendered)
            ax.set_title(subtitle, fontsize=10)
            ax.axis("off")
        axes[row_idx, 0].set_ylabel(label, fontsize=13, fontweight="bold")
    fig.suptitle(f"Figure 9. Suspicious-Calcification Detection Errors — {run.title}", fontsize=15)
    fig.text(
        0.5,
        0.01,
        "Magenta: false-positive prediction; orange: missed ground truth; green: other ground truth; red: other predictions.",
        ha="center",
        fontsize=8,
    )
    save_figure(fig, output_base)


def figure_10_best_confusion_detail(
    matrix: np.ndarray,
    best_run: RunInfo,
    selection_rule: str,
    output_base: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    image1 = plot_cm_on_axis(axes[0], matrix, "Raw detection counts", normalized=False)
    image2 = plot_cm_on_axis(axes[1], matrix, "Row-normalized rates", normalized=True)
    fig.colorbar(image1, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(image2, ax=axes[1], fraction=0.046, pad=0.04)
    fig.suptitle(
        f"Figure 10. Detailed Confusion Matrix of the Selected Model\n{best_run.title} — selected by {selection_rule}",
        fontsize=14,
    )
    save_figure(fig, output_base)


def figure_11_model_comparison(runs: Sequence[RunInfo], output_base: Path) -> None:
    rows = []
    for run in runs:
        overall = metric_row(run, "all")
        rows.append(
            {
                "Architecture": "YOLOv8s" if run.model_family == "yolov8s" else "Faster R-CNN",
                "Variant": "Raw PNG" if run.variant == "raw" else "Crop+CLAHE",
                "mAP50-95": safe_float(overall.get("mAP50-95")),
                "mAP50": safe_float(overall.get("mAP50")),
            }
        )
    df = pd.DataFrame(rows)
    architectures = [a for a in ["YOLOv8s", "Faster R-CNN"] if a in set(df["Architecture"])]
    variants = [v for v in ["Raw PNG", "Crop+CLAHE"] if v in set(df["Variant"])]
    x = np.arange(len(architectures))
    width = 0.36 if len(variants) > 1 else 0.55

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, metric, ylabel in [
        (axes[0], "mAP50", "Test mAP50"),
        (axes[1], "mAP50-95", "Test mAP50-95"),
    ]:
        for idx, variant in enumerate(variants):
            values = []
            for architecture in architectures:
                sub = df[(df["Architecture"] == architecture) & (df["Variant"] == variant)]
                values.append(float(sub[metric].iloc[0]) if len(sub) else np.nan)
            positions = x + (idx - (len(variants) - 1) / 2) * width
            bars = ax.bar(positions, values, width, label=variant)
            for bar, value in zip(bars, values):
                if not np.isnan(value):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.004, f"{value:.3f}", ha="center", fontsize=9)
        ax.set_xticks(x, architectures)
        ax.set_ylabel(ylabel)
        ymax = max(0.25, float(np.nanmax(df[metric])) * 1.25)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    axes[0].set_title("Paper-equivalent mAP50 comparison")
    axes[1].set_title("Primary COCO mAP50-95 comparison")
    fig.suptitle("Figure 11. Effect of Architecture and Preprocessing on Detection Performance", fontsize=15)
    save_figure(fig, output_base)


# -----------------------------------------------------------------------------
# Supplementary figures
# -----------------------------------------------------------------------------
def supplementary_training_curves(runs: Sequence[RunInfo], output_base: Path) -> None:
    available = []
    for run in runs:
        log = first_existing([
            run.run_dir / "logs" / "train_log.csv",
            run.run_dir / "train_log.csv",
        ])
        if log is not None:
            available.append((run, log))
    if not available:
        return
    fig, axes = plt.subplots(len(available), 2, figsize=(12, 4.2 * len(available)))
    axes = np.asarray(axes).reshape(len(available), 2)
    for row_idx, (run, log) in enumerate(available):
        df = pd.read_csv(log)
        df.columns = [str(c).strip() for c in df.columns]
        epoch = df["epoch"] if "epoch" in df.columns else np.arange(1, len(df) + 1)
        loss_cols = [c for c in df.columns if "loss" in c.lower() and pd.api.types.is_numeric_dtype(df[c])]
        map_cols = [c for c in df.columns if ("map" in c.lower() or "AP50" in c) and pd.api.types.is_numeric_dtype(df[c])]
        for column in loss_cols[:6]:
            axes[row_idx, 0].plot(epoch, df[column], label=column)
        axes[row_idx, 0].set_title(f"{run.title} — training losses")
        axes[row_idx, 0].set_xlabel("Epoch")
        axes[row_idx, 0].legend(fontsize=7)
        axes[row_idx, 0].grid(alpha=0.2)
        for column in map_cols[:6]:
            axes[row_idx, 1].plot(epoch, df[column], label=column)
        axes[row_idx, 1].set_title(f"{run.title} — validation metrics")
        axes[row_idx, 1].set_xlabel("Epoch")
        axes[row_idx, 1].legend(fontsize=7)
        axes[row_idx, 1].grid(alpha=0.2)
    fig.suptitle("Supplementary Figure S1. Training and Validation Curves", fontsize=15)
    save_figure(fig, output_base)


def supplementary_pr_curves(runs: Sequence[RunInfo], output_base: Path) -> None:
    available = []
    for run in runs:
        path = first_existing([
            run.run_dir / "metrics" / "test_pr_curve_points.csv",
            run.run_dir / "test_pr_curve_points.csv",
        ])
        if path is not None:
            available.append((run, path))
    if not available:
        return
    fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(13, 5))
    axes = np.atleast_1d(axes)
    for ax, class_name in zip(axes, CLASS_NAMES.values()):
        for run, path in available:
            df = pd.read_csv(path)
            sub = df[df["class"].astype(str) == class_name].sort_values("recall")
            if len(sub):
                ax.plot(sub["recall"], sub["precision"], label=run.title)
        ax.set_title(class_name)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle("Supplementary Figure S2. Class-Specific Precision–Recall Curves", fontsize=15)
    save_figure(fig, output_base)


def supplementary_froc_curves(runs: Sequence[RunInfo], output_base: Path) -> None:
    available = []
    for run in runs:
        path = first_existing([
            run.run_dir / "metrics" / "test_froc_curve_points.csv",
            run.run_dir / "test_froc_curve_points.csv",
        ])
        if path is not None:
            available.append((run, path))
    if not available:
        return
    fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(13, 5))
    axes = np.atleast_1d(axes)
    for ax, class_name in zip(axes, CLASS_NAMES.values()):
        for run, path in available:
            df = pd.read_csv(path)
            sub = df[df["class"].astype(str) == class_name].sort_values("false_positives_per_image")
            if len(sub):
                ax.plot(sub["false_positives_per_image"], sub["sensitivity"], label=run.title)
        ax.set_title(class_name)
        ax.set_xlabel("False positives per image")
        ax.set_ylabel("Sensitivity")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle("Supplementary Figure S3. Free-Response ROC Curves", fontsize=15)
    save_figure(fig, output_base)


def supplementary_ap_by_size(runs: Sequence[RunInfo], output_base: Path) -> None:
    labels = [run.title.replace("Faster R-CNN ResNet50-FPN", "Faster R-CNN") for run in runs]
    x = np.arange(len(runs))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 5.8))
    for offset, (metric, name) in enumerate([
        ("AP_small", "Small"),
        ("AP_medium", "Medium"),
        ("AP_large", "Large"),
    ]):
        values = [safe_float(metric_row(run, "all").get(metric)) for run in runs]
        bars = ax.bar(x + (offset - 1) * width, values, width, label=name)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.003, f"{value:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_ylabel("Average Precision")
    ax.set_title("Supplementary Figure S4. Performance by Lesion Size")
    ax.legend(title="COCO area range")
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, output_base)


def supplementary_speed_accuracy(runs: Sequence[RunInfo], output_base: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for run in runs:
        row = metric_row(run, "all")
        latency = safe_float(row.get("model_latency_mean_ms"))
        accuracy = safe_float(row.get("mAP50-95"))
        memory = max(50.0, safe_float(row.get("gpu_peak_memory_mb")))
        ax.scatter(latency, accuracy, s=min(500, 50 + memory / 4), alpha=0.8)
        ax.annotate(
            run.title.replace("Faster R-CNN ResNet50-FPN", "Faster R-CNN"),
            (latency, accuracy), xytext=(6, 5), textcoords="offset points", fontsize=8,
        )
    ax.set_xlabel("Mean model latency (ms/image)")
    ax.set_ylabel("Test mAP50-95")
    ax.set_title("Supplementary Figure S5. Speed–Accuracy Trade-off")
    ax.grid(alpha=0.25)
    save_figure(fig, output_base)


def supplementary_threshold_sweep(runs: Sequence[RunInfo], output_base: Path) -> None:
    available = []
    for run in runs:
        path = first_existing([
            run.run_dir / "metrics" / "validation_threshold_sweep.csv",
            run.run_dir / "validation_threshold_sweep.csv",
        ])
        if path is not None:
            available.append((run, path))
    if not available:
        return
    fig, axes = plt.subplots(len(available), 1, figsize=(9, 3.8 * len(available)), squeeze=False)
    for idx, (run, path) in enumerate(available):
        df = pd.read_csv(path)
        ax = axes[idx, 0]
        for column, label in [
            ("macro_precision", "Macro precision"),
            ("macro_recall", "Macro recall"),
            ("macro_f1", "Macro F1"),
        ]:
            if column in df.columns:
                ax.plot(df["confidence"], df[column], label=label)
        ax.axvline(run.threshold, linestyle="--", linewidth=1.2, label=f"Selected={run.threshold:.2f}")
        ax.set_title(run.title)
        ax.set_xlabel("Confidence threshold")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Supplementary Figure S6. Validation Threshold Selection", fontsize=15)
    save_figure(fig, output_base)


def supplementary_all_model_qualitative(
    raw_dir: Path,
    coco: dict,
    runs: Sequence[RunInfo],
    predictions_lookup: Dict[str, List[dict]],
    output_base: Path,
    max_images: int = 4,
) -> None:
    anns_by_image = annotations_by_image(coco)
    image_by_id = {int(info["id"]): info for info in coco.get("images", [])}
    candidate_ids = [image_id for image_id, anns in anns_by_image.items() if anns]
    candidate_ids = sorted(candidate_ids)[:max_images]
    if not candidate_ids:
        return
    fig, axes = plt.subplots(len(candidate_ids), len(runs) + 1, figsize=(4.2 * (len(runs) + 1), 5.5 * len(candidate_ids)))
    axes = np.asarray(axes).reshape(len(candidate_ids), len(runs) + 1)
    for row_idx, image_id in enumerate(candidate_ids):
        info = image_by_id[image_id]
        image = Image.open(image_path(raw_dir, info)).convert("RGB")
        gt_panel = draw_boxes_pil(image, gt_anns=anns_by_image.get(image_id, []), show_scores=False)
        axes[row_idx, 0].imshow(gt_panel)
        axes[row_idx, 0].set_title("Ground truth")
        axes[row_idx, 0].axis("off")
        for col_idx, run in enumerate(runs, start=1):
            preds = [
                pred for pred in predictions_lookup[run.run_name]
                if int(pred["image_id"]) == image_id and safe_float(pred.get("score")) >= run.threshold
            ]
            panel = draw_boxes_pil(image, predictions=preds)
            axes[row_idx, col_idx].imshow(panel)
            axes[row_idx, col_idx].set_title(run.title.replace("Faster R-CNN ResNet50-FPN", "Faster R-CNN"), fontsize=9)
            axes[row_idx, col_idx].axis("off")
    fig.suptitle("Supplementary Figure S7. Ground Truth and Model Predictions on Identical Raw Test Images", fontsize=15)
    save_figure(fig, output_base)


# -----------------------------------------------------------------------------
# Reporting and orchestration
# -----------------------------------------------------------------------------
def create_output_structure(output_dir: Path, overwrite: bool) -> Dict[str, Path]:
    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    dirs = {
        "root": output_dir,
        "figures": output_dir / "figures",
        "tables": output_dir / "tables",
        "supplementary": output_dir / "supplementary",
        "data": output_dir / "data",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def write_readme(
    output_dir: Path,
    project_root: Path,
    runs: Sequence[RunInfo],
    best_run: RunInfo,
    selection_rule: str,
    preprocessing_identity: str,
    preprocessing_split: str,
) -> None:
    lines = [
        "# VinDr-Mammo Paper-Style Visual Package",
        "",
        "This directory was generated from completed experiment outputs only.",
        "",
        f"- Project root: `{project_root}`",
        f"- Best visualization model: **{best_run.title}**",
        f"- Selection rule: **{selection_rule}**",
        f"- Best model confidence threshold: **{best_run.threshold:.4f}**",
        f"- Preprocessing example identity: `{preprocessing_identity}` ({preprocessing_split})",
        "",
        "## Available experiments",
        "",
    ]
    for run in runs:
        val_text = "NA" if run.validation_map5095 is None else f"{run.validation_map5095:.4f}"
        lines.append(f"- {run.title}: validation mAP50-95={val_text}, threshold={run.threshold:.2f}")
    lines += [
        "",
        "## Main figures",
        "",
        "1. Representative dataset examples",
        "2. Preprocessing pipeline",
        "3. CLAHE intensity histograms",
        "4. Overall detection workflow",
        "5–7. Core experiment confusion matrices",
        "8. Correct detection examples",
        "9. Calcification FP/FN examples",
        "10. Selected-model raw and normalized confusion matrices",
        "11. Architecture/preprocessing comparison",
        "",
        "## Interpretation caution",
        "",
        "The literature-context table is descriptive only. Dataset size, split policy, lesion definition, image resolution, preprocessing and metric implementations differ across studies; therefore its values must not be treated as a direct leaderboard.",
        "",
    ]
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all paper-style VinDr-Mammo figures and tables")
    parser.add_argument("--project-root", default="/content/drive/MyDrive/vindr_mammo")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default: <project-root>/experiments_final/paper_visuals",
    )
    parser.add_argument("--strict", action="store_true", help="Require all four canonical runs.")
    parser.add_argument("--overwrite", action="store_true", help="Replace the existing output directory.")
    parser.add_argument("--max-correct-examples", type=int, default=6)
    parser.add_argument("--max-error-examples", type=int, default=3)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    args = parser.parse_args()

    project_root = Path(args.project_root)
    if not project_root.exists():
        try:
            from google.colab import drive  # type: ignore
            drive.mount("/content/drive")
        except Exception:
            pass
    if not project_root.exists():
        raise FileNotFoundError(f"Project root not found: {project_root}")

    output_dir = Path(args.output_dir) if args.output_dir else project_root / EXPERIMENT_ROOT_NAME / "paper_visuals"
    dirs = create_output_structure(output_dir, overwrite=args.overwrite)

    raw_dir = find_prepared_dataset(project_root, "raw")
    crop_dir = find_prepared_dataset(project_root, "crop_clahe")
    test_coco = read_json(coco_path(raw_dir, "test"))
    runs = load_runs(project_root, strict=args.strict)
    best_run, selection_rule = choose_best_run(runs)
    print(f"[select] Best model for qualitative figures: {best_run.title} ({selection_rule})")

    predictions_lookup = {run.run_name: read_json(run.prediction_json) for run in runs}
    best_predictions = predictions_lookup[best_run.run_name]

    # ------------------------------------------------------------------
    # Tables
    # ------------------------------------------------------------------
    dataset_table = build_dataset_summary(raw_dir)
    save_table(
        dataset_table,
        "Table 1. Final VinDr-Mammo Split and Annotation Summary",
        dirs["tables"] / "table_01_dataset_split_summary.csv",
        dirs["tables"] / "table_01_dataset_split_summary",
        note="Counts are read directly from the final Raw COCO annotation files.",
        digits=0,
    )

    config_table = build_experiment_configuration(runs)
    save_table(
        config_table,
        "Table 2. Experiment Configuration",
        dirs["tables"] / "table_02_experiment_configuration.csv",
        dirs["tables"] / "table_02_experiment_configuration",
        note="Configuration follows the uploaded final training scripts.",
    )

    preprocessing_table = build_preprocessing_comparison(runs)
    if len(preprocessing_table):
        save_table(
            preprocessing_table,
            "Table 3. Raw PNG vs Crop+CLAHE",
            dirs["tables"] / "table_03_preprocessing_comparison.csv",
            dirs["tables"] / "table_03_preprocessing_comparison",
            note="Only architecture pairs with both completed Raw and Crop+CLAHE runs are included.",
        )

    # Tables 4–6 are assigned to the three core experiment equivalents.
    core_specs = [
        ("yolov8s", "raw", 4),
        ("fasterrcnn", "raw", 5),
        ("fasterrcnn", "crop_clahe", 6),
    ]
    run_lookup = {(run.model_family, run.variant): run for run in runs}
    for family, variant, number in core_specs:
        run = run_lookup.get((family, variant))
        if run is None:
            continue
        table = build_per_class_table(run)
        save_table(
            table,
            f"Table {number}. Per-Class Test Results — {run.title}",
            dirs["tables"] / f"table_{number:02d}_{run.run_name}_per_class.csv",
            dirs["tables"] / f"table_{number:02d}_{run.run_name}_per_class",
            note=f"Precision/Recall/F1 use the validation-selected confidence threshold ({run.threshold:.2f}).",
        )

    all_metrics = build_all_metric_table(runs)
    save_table(
        all_metrics,
        "Table 7. Overall Final Experiment Results",
        dirs["tables"] / "table_07_all_experiment_results.csv",
        dirs["tables"] / "table_07_all_experiment_results",
        note="mAP metrics are COCO AP values computed on the shared Raw test annotations.",
    )
    save_table(
        all_metrics[["Experiment", "mAP50-95", "mAP50", "AP75", "Macro P", "Macro R", "Macro F1"]],
        "Table 8. Architecture and Preprocessing Comparison",
        dirs["tables"] / "table_08_architecture_comparison.csv",
        dirs["tables"] / "table_08_architecture_comparison",
    )

    computational = build_computational_table(runs)
    save_table(
        computational,
        "Table 9. Computational Metrics",
        dirs["tables"] / "table_09_computational_metrics.csv",
        dirs["tables"] / "table_09_computational_metrics",
        note="Latency is model-only timing; FPS is end-to-end throughput. Parameter/FLOP values are not invented when absent from completed outputs.",
        digits=2,
    )

    # Adapt the paper's transfer-learning tables to the actual experiment question:
    # same test set, architecture/preprocessing changes.
    if len(preprocessing_table):
        save_table(
            preprocessing_table,
            "Table 10. Same-Architecture Cross-Preprocessing Comparison",
            dirs["tables"] / "table_10_cross_preprocessing_results.csv",
            dirs["tables"] / "table_10_cross_preprocessing_results",
            note="This is the project-specific counterpart of the paper's cross-domain comparison; no cross-dataset transfer-learning experiment was performed.",
        )

    efficiency = build_efficiency_tradeoff(runs)
    save_table(
        efficiency,
        "Table 11. Performance–Efficiency Trade-off",
        dirs["tables"] / "table_11_performance_efficiency_tradeoff.csv",
        dirs["tables"] / "table_11_performance_efficiency_tradeoff",
        digits=3,
    )

    literature = build_literature_context(best_run)
    save_table(
        literature,
        "Table 12. Literature Context and Current Project",
        dirs["tables"] / "table_12_literature_context.csv",
        dirs["tables"] / "table_12_literature_context",
        note="Descriptive context only; values are not directly comparable because protocols differ.",
        digits=3,
    )

    # ------------------------------------------------------------------
    # Main paper-equivalent figures
    # ------------------------------------------------------------------
    representative_identity = figure_01_dataset_examples(
        raw_dir,
        test_coco,
        dirs["figures"] / "figure_01_representative_vindr_examples",
    )

    prep_identity, prep_split, raw_image, crop_only, enhanced, final_crop = resolve_preprocessing_example(
        raw_dir,
        crop_dir,
        representative_identity,
        preferred_split="test",
    )
    figure_02_preprocessing_pipeline(
        raw_image,
        crop_only,
        enhanced,
        final_crop,
        dirs["figures"] / "figure_02_preprocessing_pipeline",
    )
    figure_03_histograms(
        crop_only,
        final_crop,
        dirs["figures"] / "figure_03_clahe_histograms",
    )

    # Use a strong true-positive image for Figures 4 and 8 where possible.
    tp_examples = collect_true_positive_examples(
        test_coco,
        best_predictions,
        best_run.threshold,
        max_examples=max(1, args.max_correct_examples),
        iou_threshold=args.iou_threshold,
    )
    pipeline_identity = identity_of_image(tp_examples[0]["image"]) if tp_examples else prep_identity
    # Resolve corresponding preprocessed image for the pipeline identity.
    _, _, _, _, _, pipeline_crop = resolve_preprocessing_example(
        raw_dir, crop_dir, pipeline_identity, preferred_split="test"
    )
    figure_04_overall_pipeline(
        raw_dir,
        crop_dir,
        test_coco,
        best_run,
        best_predictions,
        pipeline_identity,
        pipeline_crop,
        dirs["figures"] / "figure_04_overall_detection_pipeline",
    )

    cm_lookup: Dict[str, np.ndarray] = {}
    for run in runs:
        cm_lookup[run.run_name] = compute_confusion_matrix(
            test_coco,
            predictions_lookup[run.run_name],
            confidence=run.threshold,
            iou_threshold=args.iou_threshold,
        )
        pd.DataFrame(
            cm_lookup[run.run_name],
            index=[BACKGROUND_NAME] + list(CLASS_NAMES.values()),
            columns=[BACKGROUND_NAME] + list(CLASS_NAMES.values()),
        ).to_csv(dirs["data"] / f"{run.run_name}_confusion_matrix.csv", encoding="utf-8-sig")

    figure_run_map = [
        (5, run_lookup.get(("yolov8s", "raw"))),
        (6, run_lookup.get(("fasterrcnn", "raw"))),
        (7, run_lookup.get(("fasterrcnn", "crop_clahe")) or run_lookup.get(("yolov8s", "crop_clahe"))),
    ]
    for number, run in figure_run_map:
        if run is None:
            continue
        save_single_confusion_figure(
            cm_lookup[run.run_name],
            run,
            number,
            dirs["figures"] / f"figure_{number:02d}_{run.run_name}_confusion_matrix",
        )

    figure_08_correct_detections(
        raw_dir,
        test_coco,
        best_predictions,
        best_run,
        dirs["figures"] / "figure_08_correct_detection_examples",
        max_examples=args.max_correct_examples,
        iou_threshold=args.iou_threshold,
    )
    figure_09_calcification_errors(
        raw_dir,
        test_coco,
        best_predictions,
        best_run,
        dirs["figures"] / "figure_09_calcification_fp_fn_examples",
        max_each=args.max_error_examples,
        iou_threshold=args.iou_threshold,
    )
    figure_10_best_confusion_detail(
        cm_lookup[best_run.run_name],
        best_run,
        selection_rule,
        dirs["figures"] / "figure_10_best_model_confusion_raw_normalized",
    )
    figure_11_model_comparison(
        runs,
        dirs["figures"] / "figure_11_model_preprocessing_map_comparison",
    )

    # ------------------------------------------------------------------
    # Supplementary presentation figures
    # ------------------------------------------------------------------
    supplementary_training_curves(
        runs,
        dirs["supplementary"] / "supp_01_training_validation_curves",
    )
    supplementary_pr_curves(
        runs,
        dirs["supplementary"] / "supp_02_precision_recall_curves",
    )
    supplementary_froc_curves(
        runs,
        dirs["supplementary"] / "supp_03_froc_curves",
    )
    supplementary_ap_by_size(
        runs,
        dirs["supplementary"] / "supp_04_ap_by_lesion_size",
    )
    supplementary_speed_accuracy(
        runs,
        dirs["supplementary"] / "supp_05_speed_accuracy_tradeoff",
    )
    supplementary_threshold_sweep(
        runs,
        dirs["supplementary"] / "supp_06_validation_threshold_sweep",
    )
    supplementary_all_model_qualitative(
        raw_dir,
        test_coco,
        runs,
        predictions_lookup,
        dirs["supplementary"] / "supp_07_same_images_all_model_predictions",
        max_images=4,
    )

    # Machine-readable manifest.
    manifest_rows = []
    for category in ["figures", "tables", "supplementary", "data"]:
        for path in sorted(dirs[category].glob("*")):
            if path.is_file():
                manifest_rows.append(
                    {
                        "category": category,
                        "file": path.name,
                        "relative_path": str(path.relative_to(output_dir)),
                        "size_bytes": path.stat().st_size,
                    }
                )
    pd.DataFrame(manifest_rows).to_csv(output_dir / "manifest.csv", index=False, encoding="utf-8-sig")
    write_readme(
        output_dir,
        project_root,
        runs,
        best_run,
        selection_rule,
        prep_identity,
        prep_split,
    )

    print("\n[done] Paper-style visual package saved to:")
    print(f"  {output_dir}")
    print(f"  Main figures: {dirs['figures']}")
    print(f"  Tables:       {dirs['tables']}")
    print(f"  Supplementary:{dirs['supplementary']}")


if __name__ == "__main__":
    main()
