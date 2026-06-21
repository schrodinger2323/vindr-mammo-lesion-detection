"""
Shared utilities for the final VinDr-Mammo experiments.

Model-specific scripts should keep their own training and inference behavior.
This module only handles dataset lookup/copying, COCO JSON evaluation,
validation-threshold selection, and common plots.
"""

from __future__ import annotations

import json
import random
import shutil
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


SEED = 42
SUBSET_NAME = "target2class_subset_v2_medium_balanced"
CLASS_NAMES = {1: "Mass", 2: "Suspicious Calcification"}
CLASS_COLORS = {1: (255, 90, 70), 2: (35, 135, 255)}
EXPERIMENT_ROOT_NAME = "experiments_final"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except Exception:
        pass


def project_root_from_arg(path: str) -> Path:
    root = Path(path)
    if root.exists():
        return root
    try:
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive")
    except Exception:
        pass
    return root


def prepared_dataset_candidates(project_root: Path, variant: str) -> List[Path]:
    base = project_root / "dataset" / "prepared_datasets"
    if variant == "raw":
        return [base / f"{SUBSET_NAME}_raw_png_2class", base / SUBSET_NAME]
    if variant == "crop_clahe":
        return [base / f"{SUBSET_NAME}_crop_clahe_2class"]
    raise ValueError(f"Unknown dataset variant: {variant}")


def find_prepared_dataset(project_root: Path, variant: str) -> Path:
    for candidate in prepared_dataset_candidates(project_root, variant):
        if (candidate / "annotations" / "instances_train.json").exists():
            return candidate
    checked = "\n".join(str(p) for p in prepared_dataset_candidates(project_root, variant))
    raise FileNotFoundError(f"Prepared {variant} dataset not found. Checked:\n{checked}")


def coco_ann_path(dataset_dir: Path, split: str) -> Path:
    return dataset_dir / "annotations" / f"instances_{split}.json"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def image_identity_set(coco_data: dict) -> set:
    ids = set()
    for img in coco_data["images"]:
        ids.add(str(img.get("original_image_id") or Path(img["file_name"]).stem))
    return ids


def validate_crop_matches_raw_splits(project_root: Path, crop_dir: Path) -> None:
    raw_dir = find_prepared_dataset(project_root, "raw")
    for split in ("train", "val", "test"):
        raw_ids = image_identity_set(load_json(coco_ann_path(raw_dir, split)))
        crop_ids = image_identity_set(load_json(coco_ann_path(crop_dir, split)))
        if raw_ids != crop_ids:
            missing = sorted(raw_ids - crop_ids)[:5]
            extra = sorted(crop_ids - raw_ids)[:5]
            raise ValueError(
                f"{split} split mismatch between Raw and Crop+CLAHE. "
                f"Missing examples={missing}, extra examples={extra}"
            )


def ensure_local_dataset(project_root: Path, variant: str, work_root: Path) -> Path:
    """Copy the prepared dataset to Colab local disk and keep split files intact."""
    source = find_prepared_dataset(project_root, variant)
    suffix = "raw_png_2class" if variant == "raw" else "crop_clahe_2class"
    local_dir = work_root / "datasets" / f"{SUBSET_NAME}_{suffix}"
    if not local_dir.exists():
        print(f"[data] Copying prepared dataset:\n  {source}\n  -> {local_dir}")
        shutil.copytree(source, local_dir)
    else:
        print(f"[data] Using existing local dataset: {local_dir}")

    if variant == "crop_clahe":
        validate_crop_matches_raw_splits(project_root, local_dir)

    # Ultralytics reads this file; the COCO annotations remain the source for
    # common validation/test evaluation.
    (local_dir / "data_final.yaml").write_text(
        "\n".join(
            [
                f"path: {local_dir}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "nc: 2",
                "names:",
                "  0: Mass",
                "  1: Suspicious Calcification",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return local_dir


def experiment_name(model_family: str, variant: str) -> str:
    if model_family == "yolov8s" and variant == "raw":
        return "yolov8s_raw_png"
    if model_family == "fasterrcnn" and variant == "raw":
        return "fasterrcnn_resnet50_fpn_raw_png"
    if model_family == "yolov8s" and variant == "crop_clahe":
        return "yolov8s_crop_clahe"
    if model_family == "fasterrcnn" and variant == "crop_clahe":
        return "fasterrcnn_resnet50_fpn_crop_clahe"
    raise ValueError(f"Unknown experiment: {model_family}, {variant}")


def display_name(model_family: str, variant: str) -> str:
    model = "YOLOv8s" if model_family == "yolov8s" else "Faster R-CNN ResNet50-FPN"
    data = "Raw PNG" if variant == "raw" else "Crop+CLAHE"
    return f"{model} + {data}"


def make_output_dirs(project_root: Path, model_family: str, variant: str, overwrite: bool = False) -> Dict[str, Path]:
    run_dir = project_root / EXPERIMENT_ROOT_NAME / experiment_name(model_family, variant)
    if overwrite and run_dir.exists():
        shutil.rmtree(run_dir)
    dirs = {
        "run": run_dir,
        "train": run_dir / "train",
        "weights": run_dir / "train" / "weights",
        "logs": run_dir / "logs",
        "predictions": run_dir / "predictions",
        "metrics": run_dir / "metrics",
        "figures": run_dir / "figures",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def copy_file(src: Path, dst: Path) -> None:
    if src.exists():
        if src.resolve() == dst.resolve():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def reset_gpu_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def gpu_peak_memory_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024**2))
    except Exception:
        pass
    return 0.0


def torch_device(device_arg: str):
    import torch

    if device_arg == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if device_arg.startswith("cuda"):
        return torch.device(device_arg)
    return torch.device(f"cuda:{device_arg}")


def xyxy_to_xywh(box: Sequence[float]) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def xywh_to_xyxy(box: Sequence[float]) -> List[float]:
    x, y, w, h = [float(v) for v in box]
    return [x, y, x + w, y + h]


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def image_name_to_id(coco_data: dict) -> Dict[str, int]:
    return {Path(img["file_name"]).name: int(img["id"]) for img in coco_data["images"]}


def coco_eval(gt_json: Path, pred_json: Path, out_json: Path) -> dict:
    """Evaluate predictions with the same pycocotools COCOeval code path."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(gt_json))
    gt.dataset.setdefault("info", {})
    predictions = load_json(pred_json)
    if len(predictions) == 0:
        metrics = {
            "mAP50-95": 0.0,
            "mAP50": 0.0,
            "AP75": 0.0,
            "AP_small": 0.0,
            "AP_medium": 0.0,
            "AP_large": 0.0,
            "per_class": {
                name: {
                    "mAP50-95": 0.0,
                    "mAP50": 0.0,
                    "AP75": 0.0,
                    "AP_small": 0.0,
                    "AP_medium": 0.0,
                    "AP_large": 0.0,
                }
                for name in CLASS_NAMES.values()
            },
        }
        write_json(out_json, metrics)
        return metrics

    dt = gt.loadRes(str(pred_json))
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.params.imgIds = sorted(gt.getImgIds())
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    area_to_idx = {name: idx for idx, name in enumerate(evaluator.params.areaRngLbl)}
    max_det_idx = len(evaluator.params.maxDets) - 1
    iou_thresholds = np.asarray(evaluator.params.iouThrs)

    def mean_precision(cat_idx: int, area_name: str, iou: Optional[float] = None) -> float:
        precision = evaluator.eval["precision"]  # T x R x K x A x M
        values = precision[:, :, cat_idx, area_to_idx[area_name], max_det_idx]
        if iou is not None:
            t_idx = int(np.where(np.isclose(iou_thresholds, iou))[0][0])
            values = values[t_idx : t_idx + 1, :]
        values = values[values > -1]
        return float(np.mean(values)) if values.size else 0.0

    per_class = {}
    for cat_idx, cat_id in enumerate(evaluator.params.catIds):
        name = gt.cats[int(cat_id)]["name"]
        per_class[name] = {
            "mAP50-95": mean_precision(cat_idx, "all"),
            "mAP50": mean_precision(cat_idx, "all", 0.50),
            "AP75": mean_precision(cat_idx, "all", 0.75),
            "AP_small": mean_precision(cat_idx, "small"),
            "AP_medium": mean_precision(cat_idx, "medium"),
            "AP_large": mean_precision(cat_idx, "large"),
        }

    metrics = {
        "mAP50-95": float(evaluator.stats[0]),
        "mAP50": float(evaluator.stats[1]),
        "AP75": float(evaluator.stats[2]),
        "AP_small": float(evaluator.stats[3]),
        "AP_medium": float(evaluator.stats[4]),
        "AP_large": float(evaluator.stats[5]),
        "per_class": per_class,
    }
    write_json(out_json, metrics)
    return metrics


def build_raw_eval_dataset(project_root: Path, variant: str, work_root: Path, current_dataset_dir: Path) -> Path:
    if variant == "raw":
        return current_dataset_dir
    return ensure_local_dataset(project_root, "raw", work_root)


def crop_predictions_to_raw(
    crop_dataset_dir: Path,
    raw_dataset_dir: Path,
    split: str,
    predictions: Sequence[dict],
    out_json: Optional[Path] = None,
) -> List[dict]:
    """Map Crop+CLAHE prediction boxes back to Raw PNG COCO image IDs/coords."""
    raw_coco = load_json(coco_ann_path(raw_dataset_dir, split))
    crop_coco = load_json(coco_ann_path(crop_dataset_dir, split))
    raw_by_identity = {
        str(img.get("original_image_id") or Path(img["file_name"]).stem): img for img in raw_coco["images"]
    }
    crop_identity_by_id = {
        int(img["id"]): str(img.get("original_image_id") or Path(img["file_name"]).stem) for img in crop_coco["images"]
    }

    log_path = crop_dataset_dir / "logs" / "crop_clahe_transform_log.csv"
    if not log_path.exists():
        raise FileNotFoundError(f"Crop transform log not found: {log_path}")
    log_df = pd.read_csv(log_path)
    split_df = log_df[log_df["split"].astype(str) == split].copy()
    transform_by_identity = {str(row["image_id"]): row for _, row in split_df.iterrows()}

    crop_identities = set(crop_identity_by_id.values())
    missing_raw = sorted(crop_identities - set(raw_by_identity))
    missing_transform = sorted(crop_identities - set(transform_by_identity))
    if missing_raw:
        raise ValueError(
            f"{split}: Crop images missing from Raw evaluation dataset: "
            f"{missing_raw[:20]}"
        )
    if missing_transform:
        raise ValueError(
            f"{split}: Crop images missing from crop_clahe_transform_log.csv: "
            f"{missing_transform[:20]}"
        )

    converted = []
    for pred in predictions:
        image_id = int(pred["image_id"])
        if image_id not in crop_identity_by_id:
            raise KeyError(
                f"{split}: Prediction references unknown Crop COCO image_id={image_id}"
            )
        identity = crop_identity_by_id[image_id]
        raw_img = raw_by_identity[identity]
        transform = transform_by_identity[identity]
        x, y, w, h = [float(v) for v in pred["bbox"]]
        x1 = x + float(transform["crop_x1"])
        y1 = y + float(transform["crop_y1"])
        x2 = x1 + w
        y2 = y1 + h
        raw_w = float(raw_img["width"])
        raw_h = float(raw_img["height"])
        x1 = min(max(0.0, x1), raw_w)
        y1 = min(max(0.0, y1), raw_h)
        x2 = min(max(0.0, x2), raw_w)
        y2 = min(max(0.0, y2), raw_h)
        if x2 <= x1 or y2 <= y1:
            continue
        new_pred = deepcopy(pred)
        new_pred["image_id"] = int(raw_img["id"])
        new_pred["bbox"] = [
            round(float(x1), 4),
            round(float(y1), 4),
            round(float(max(0.0, x2 - x1)), 4),
            round(float(max(0.0, y2 - y1)), 4),
        ]
        converted.append(new_pred)

    if out_json is not None:
        write_json(out_json, converted)
    return converted


def evaluation_predictions(
    model_family: str,
    variant: str,
    dataset_dir: Path,
    eval_dataset_dir: Path,
    dirs: Dict[str, Path],
    split: str,
    predictions: Sequence[dict],
) -> List[dict]:
    if variant != "crop_clahe":
        return list(predictions)
    out_json = dirs["predictions"] / f"{split}_predictions_raw_coords.json"
    return crop_predictions_to_raw(dataset_dir, eval_dataset_dir, split, predictions, out_json)


def group_annotations(gt_data: dict) -> Dict[int, List[dict]]:
    anns_by_image: Dict[int, List[dict]] = {}
    for ann in gt_data["annotations"]:
        anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)
    return anns_by_image


def group_predictions(predictions: Sequence[dict], confidence: float) -> Dict[int, List[dict]]:
    preds_by_image: Dict[int, List[dict]] = {}
    for pred in predictions:
        if float(pred["score"]) >= confidence:
            preds_by_image.setdefault(int(pred["image_id"]), []).append(pred)
    return preds_by_image


def index_predictions_by_image(predictions: Sequence[dict]) -> Dict[int, List[dict]]:
    preds_by_image: Dict[int, List[dict]] = {}
    for pred in predictions:
        preds_by_image.setdefault(int(pred["image_id"]), []).append(pred)
    for image_id in preds_by_image:
        preds_by_image[image_id].sort(key=lambda x: float(x["score"]), reverse=True)
    return preds_by_image


def threshold_indexed_predictions(
    indexed_predictions: Dict[int, List[dict]], confidence: float
) -> Dict[int, List[dict]]:
    return {
        image_id: [pred for pred in preds if float(pred["score"]) >= confidence]
        for image_id, preds in indexed_predictions.items()
    }


def class_sensitive_counts_from_data(
    gt_data: dict,
    anns_by_image: Dict[int, List[dict]],
    preds_by_image: Dict[int, List[dict]],
    iou_threshold: float = 0.5,
) -> Dict[int, dict]:
    counts = {cid: {"tp": 0, "fp": 0, "fn": 0} for cid in CLASS_NAMES}

    for img in gt_data["images"]:
        image_id = int(img["id"])
        gt_anns = anns_by_image.get(image_id, [])
        gt_boxes = [xywh_to_xyxy(ann["bbox"]) for ann in gt_anns]
        gt_labels = [int(ann["category_id"]) for ann in gt_anns]
        preds = sorted(preds_by_image.get(image_id, []), key=lambda x: float(x["score"]), reverse=True)
        matched_gt = set()

        for pred in preds:
            pred_box = xywh_to_xyxy(pred["bbox"])
            pred_label = int(pred["category_id"])
            best_iou = -1.0
            best_idx = -1
            for idx, (gt_box, gt_label) in enumerate(zip(gt_boxes, gt_labels)):
                if idx in matched_gt or gt_label != pred_label:
                    continue
                iou = box_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx >= 0 and best_iou >= iou_threshold:
                matched_gt.add(best_idx)
                counts[pred_label]["tp"] += 1
            else:
                counts[pred_label]["fp"] += 1

        for idx, gt_label in enumerate(gt_labels):
            if idx not in matched_gt:
                counts[gt_label]["fn"] += 1

    return counts


def confusion_matrix_from_data(
    gt_data: dict,
    anns_by_image: Dict[int, List[dict]],
    preds_by_image: Dict[int, List[dict]],
    iou_threshold: float = 0.5,
) -> np.ndarray:
    cm_ids = [0] + sorted(CLASS_NAMES)
    cm = np.zeros((len(cm_ids), len(cm_ids)), dtype=int)


    for img in gt_data["images"]:
        image_id = int(img["id"])
        gt_anns = anns_by_image.get(image_id, [])
        gt_boxes = [xywh_to_xyxy(ann["bbox"]) for ann in gt_anns]
        gt_labels = [int(ann["category_id"]) for ann in gt_anns]
        preds = sorted(preds_by_image.get(image_id, []), key=lambda x: float(x["score"]), reverse=True)
        matched_gt = set()

        for pred in preds:
            pred_box = xywh_to_xyxy(pred["bbox"])
            pred_label = int(pred["category_id"])
            best_iou = -1.0
            best_idx = -1
            for idx, gt_box in enumerate(gt_boxes):
                if idx in matched_gt:
                    continue
                iou = box_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx >= 0 and best_iou >= iou_threshold:
                gt_label = gt_labels[best_idx]
                matched_gt.add(best_idx)
                cm[cm_ids.index(gt_label), cm_ids.index(pred_label)] += 1
            else:
                cm[0, cm_ids.index(pred_label)] += 1

        for idx, gt_label in enumerate(gt_labels):
            if idx not in matched_gt:
                cm[cm_ids.index(gt_label), 0] += 1

    return cm


def greedy_class_sensitive_counts(gt_json: Path, predictions: Sequence[dict], confidence: float, iou_threshold: float = 0.5):
    gt_data = load_json(gt_json)
    anns_by_image = group_annotations(gt_data)
    preds_by_image = group_predictions(predictions, confidence)
    return class_sensitive_counts_from_data(gt_data, anns_by_image, preds_by_image, iou_threshold)


def spatial_confusion_matrix(gt_json: Path, predictions: Sequence[dict], confidence: float, iou_threshold: float = 0.5):
    gt_data = load_json(gt_json)
    anns_by_image = group_annotations(gt_data)
    preds_by_image = group_predictions(predictions, confidence)
    return confusion_matrix_from_data(gt_data, anns_by_image, preds_by_image, iou_threshold)


def counts_to_prf1(counts: Dict[int, dict]) -> dict:
    out = {}
    total_tp = total_fp = total_fn = 0
    class_precisions, class_recalls, class_f1s = [], [], []
    for cid, vals in counts.items():
        tp, fp, fn = vals["tp"], vals["fp"], vals["fn"]
        total_tp += tp
        total_fp += fp
        total_fn += fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        class_precisions.append(precision)
        class_recalls.append(recall)
        class_f1s.append(f1)
        out[CLASS_NAMES[cid]] = {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out["all"] = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
    }
    out["macro"] = {
        "precision": float(np.mean(class_precisions)) if class_precisions else 0.0,
        "recall": float(np.mean(class_recalls)) if class_recalls else 0.0,
        "f1": float(np.mean(class_f1s)) if class_f1s else 0.0,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
    }
    return out


def select_validation_threshold(gt_json: Path, val_predictions: Sequence[dict], out_csv: Path) -> float:
    gt_data = load_json(gt_json)
    anns_by_image = group_annotations(gt_data)
    indexed_predictions = index_predictions_by_image(val_predictions)
    thresholds = np.linspace(0.01, 0.99, 99).round(4)
    rows = []
    for threshold in thresholds:
        preds_by_image = threshold_indexed_predictions(indexed_predictions, float(threshold))
        counts = class_sensitive_counts_from_data(gt_data, anns_by_image, preds_by_image)
        prf1 = counts_to_prf1(counts)
        row = {
            "confidence": float(threshold),
            "macro_precision": prf1["macro"]["precision"],
            "macro_recall": prf1["macro"]["recall"],
            "macro_f1": prf1["macro"]["f1"],
            "micro_precision": prf1["all"]["precision"],
            "micro_recall": prf1["all"]["recall"],
            "micro_f1": prf1["all"]["f1"],
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df) == 0:
        return 0.5
    df.sort_values("confidence").to_csv(out_csv, index=False)
    best = df.sort_values(["macro_f1", "macro_recall", "macro_precision"], ascending=False).iloc[0]
    return float(best["confidence"])


def pr_froc_points(gt_json: Path, predictions: Sequence[dict]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    gt_data = load_json(gt_json)
    anns_by_image = group_annotations(gt_data)
    indexed_predictions = index_predictions_by_image(predictions)
    n_images = max(1, len(gt_data["images"]))
    thresholds = np.linspace(0.01, 0.99, 99)
    pr_rows = []
    froc_rows = []
    for threshold in thresholds:
        preds_by_image = threshold_indexed_predictions(indexed_predictions, float(threshold))
        counts = class_sensitive_counts_from_data(gt_data, anns_by_image, preds_by_image)
        prf1 = counts_to_prf1(counts)
        for label, vals in prf1.items():
            pr_rows.append({"confidence": threshold, "class": label, **vals})
        for cid, vals in counts.items():
            tp, fp, fn = vals["tp"], vals["fp"], vals["fn"]
            sensitivity = tp / (tp + fn) if tp + fn else 0.0
            froc_rows.append(
                {
                    "confidence": threshold,
                    "class": CLASS_NAMES[cid],
                    "sensitivity": sensitivity,
                    "false_positives_per_image": fp / n_images,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                }
            )
        all_vals = prf1["all"]
        sensitivity = all_vals["tp"] / (all_vals["tp"] + all_vals["fn"]) if all_vals["tp"] + all_vals["fn"] else 0.0
        froc_rows.append(
            {
                "confidence": threshold,
                "class": "all",
                "sensitivity": sensitivity,
                "false_positives_per_image": all_vals["fp"] / n_images,
                "tp": all_vals["tp"],
                "fp": all_vals["fp"],
                "fn": all_vals["fn"],
            }
        )
    return pd.DataFrame(pr_rows), pd.DataFrame(froc_rows)


def write_froc_operating_points(froc_df: pd.DataFrame, out_csv: Path) -> None:
    targets = [0.25, 0.5, 1.0, 2.0, 4.0]
    rows = []
    for cls_name in list(CLASS_NAMES.values()) + ["all"]:
        sub = froc_df[froc_df["class"] == cls_name].sort_values("false_positives_per_image")
        for target in targets:
            eligible = sub[sub["false_positives_per_image"] <= target]
            sensitivity = float(eligible["sensitivity"].max()) if len(eligible) else 0.0
            rows.append({"class": cls_name, "fp_per_image": target, "sensitivity": sensitivity})
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def plot_training_curves(log_csv: Path, out_png: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    if not log_csv.exists():
        return
    df = pd.read_csv(log_csv)
    df.columns = [c.strip() for c in df.columns]
    epoch = df["epoch"] if "epoch" in df.columns else np.arange(1, len(df) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    loss_cols = [c for c in df.columns if "loss" in c.lower()]
    for col in loss_cols[:6]:
        axes[0].plot(epoch, df[col], label=col)
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend(fontsize=7)

    map_cols = [c for c in df.columns if "map" in c.lower() or "AP50" in c]
    for col in map_cols:
        axes[1].plot(epoch, df[col], label=col)
    axes[1].set_title("Validation mAP")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=7)

    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, raw_png: Path, norm_png: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    labels = ["background"] + [CLASS_NAMES[cid] for cid in sorted(CLASS_NAMES)]
    for matrix, out_path, normalized in [(cm, raw_png, False), (cm, norm_png, True)]:
        if normalized:
            denom = matrix.sum(axis=1, keepdims=True)
            values = np.divide(matrix, denom, out=np.zeros_like(matrix, dtype=float), where=denom != 0)
        else:
            values = matrix
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(values, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground truth")
        ax.set_title(f"{title} confusion matrix" + (" normalized" if normalized else " raw"))
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                txt = f"{values[i, j]:.2f}" if normalized else str(int(values[i, j]))
                ax.text(j, i, txt, ha="center", va="center", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_pr_froc(pr_df: pd.DataFrame, froc_df: pd.DataFrame, out_dir: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    for cls_name in CLASS_NAMES.values():
        sub = pr_df[pr_df["class"] == cls_name].sort_values("recall")
        ax.plot(sub["recall"], sub["precision"], marker="o", label=cls_name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"{title} PR curves")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "precision_recall_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for cls_name in list(CLASS_NAMES.values()) + ["all"]:
        sub = froc_df[froc_df["class"] == cls_name].sort_values("false_positives_per_image")
        ax.plot(sub["false_positives_per_image"], sub["sensitivity"], marker="o", label=cls_name)
    ax.set_xlabel("False positives per image")
    ax.set_ylabel("Sensitivity")
    ax.set_ylim(0, 1)
    ax.set_title(f"{title} FROC curves")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "froc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_metric_rows(
    model_family: str,
    variant: str,
    coco_metrics: dict,
    prf1: dict,
    threshold: float,
    speed: dict,
) -> List[dict]:
    rows = []
    for cls_name in list(CLASS_NAMES.values()) + ["macro", "all"]:
        ap = (
            {k: coco_metrics[k] for k in ["mAP50-95", "mAP50", "AP75", "AP_small", "AP_medium", "AP_large"]}
            if cls_name == "all"
            else coco_metrics["per_class"].get(cls_name, {})
        )
        pr = prf1.get(cls_name, {})
        rows.append(
            {
                "experiment": experiment_name(model_family, variant),
                "model": display_name(model_family, variant),
                "dataset_variant": variant,
                "class": cls_name,
                "mAP50-95": ap.get("mAP50-95", 0.0),
                "mAP50": ap.get("mAP50", 0.0),
                "AP75": ap.get("AP75", 0.0),
                "AP_small": ap.get("AP_small", 0.0),
                "AP_medium": ap.get("AP_medium", 0.0),
                "AP_large": ap.get("AP_large", 0.0),
                "confidence_threshold": threshold,
                "precision": pr.get("precision", 0.0),
                "recall": pr.get("recall", 0.0),
                "f1": pr.get("f1", 0.0),
                "inference_time_sec": speed.get("total_sec", 0.0),
                "fps": speed.get("fps", 0.0),
                "end_to_end_time_sec": speed.get("end_to_end_total_sec", speed.get("total_sec", 0.0)),
                "end_to_end_fps": speed.get("end_to_end_fps", speed.get("fps", 0.0)),
                "model_latency_mean_ms": speed.get("model_latency_mean_ms", 0.0),
                "model_latency_median_ms": speed.get("model_latency_median_ms", 0.0),
                "model_latency_p95_ms": speed.get("model_latency_p95_ms", 0.0),
                "model_latency_images": speed.get("model_latency_images", 0),
                "model_latency_warmup": speed.get("model_latency_warmup", 0),
                "gpu_peak_memory_mb": speed.get("gpu_peak_memory_mb", 0.0),
            }
        )
    return rows


def finish_common_evaluation(
    model_family: str,
    variant: str,
    dataset_dir: Path,
    eval_dataset_dir: Path,
    dirs: Dict[str, Path],
    val_speed: dict,
    test_speed: dict,
) -> None:
    """Run common evaluation after model-specific val/test prediction export."""
    val_pred_path = dirs["predictions"] / "val_predictions.json"
    test_pred_path = dirs["predictions"] / "test_predictions.json"
    val_predictions = evaluation_predictions(
        model_family,
        variant,
        dataset_dir,
        eval_dataset_dir,
        dirs,
        "val",
        load_json(val_pred_path),
    )
    test_predictions = evaluation_predictions(
        model_family,
        variant,
        dataset_dir,
        eval_dataset_dir,
        dirs,
        "test",
        load_json(test_pred_path),
    )
    val_eval_pred_path = (
        dirs["predictions"] / "val_predictions_raw_coords.json" if variant == "crop_clahe" else val_pred_path
    )
    test_eval_pred_path = (
        dirs["predictions"] / "test_predictions_raw_coords.json" if variant == "crop_clahe" else test_pred_path
    )

    threshold = select_validation_threshold(
        coco_ann_path(eval_dataset_dir, "val"),
        val_predictions,
        dirs["metrics"] / "validation_threshold_sweep.csv",
    )
    val_metrics = coco_eval(coco_ann_path(eval_dataset_dir, "val"), val_eval_pred_path, dirs["metrics"] / "val_coco_metrics.json")
    test_metrics = coco_eval(
        coco_ann_path(eval_dataset_dir, "test"), test_eval_pred_path, dirs["metrics"] / "test_coco_metrics.json"
    )

    counts = greedy_class_sensitive_counts(coco_ann_path(eval_dataset_dir, "test"), test_predictions, threshold)
    cm = spatial_confusion_matrix(coco_ann_path(eval_dataset_dir, "test"), test_predictions, threshold)
    prf1 = counts_to_prf1(counts)
    pr_df, froc_df = pr_froc_points(coco_ann_path(eval_dataset_dir, "test"), test_predictions)
    pr_df.to_csv(dirs["metrics"] / "test_pr_curve_points.csv", index=False)
    froc_df.to_csv(dirs["metrics"] / "test_froc_curve_points.csv", index=False)
    write_froc_operating_points(froc_df, dirs["metrics"] / "test_froc_operating_points.csv")
    plot_pr_froc(pr_df, froc_df, dirs["figures"], display_name(model_family, variant))
    plot_confusion_matrix(
        cm,
        dirs["figures"] / "confusion_matrix_raw.png",
        dirs["figures"] / "confusion_matrix_normalized.png",
        display_name(model_family, variant),
    )

    rows = build_metric_rows(model_family, variant, test_metrics, prf1, threshold, test_speed)
    pd.DataFrame(rows).to_csv(dirs["metrics"] / "test_metrics.csv", index=False)
    write_json(
        dirs["metrics"] / "summary.json",
        {
            "experiment": experiment_name(model_family, variant),
            "model": display_name(model_family, variant),
            "seed": SEED,
            "checkpoint_selection": "validation mAP50-95 only",
            "common_ground_truth": "Raw PNG COCO validation/test annotations",
            "confidence_threshold_selection": "validation split max macro F1",
            "confidence_threshold": threshold,
            "validation_coco_metrics": val_metrics,
            "test_coco_metrics": test_metrics,
            "test_precision_recall_f1": prf1,
            "validation_inference": val_speed,
            "test_inference": test_speed,
        },
    )


def draw_boxes(image: Image.Image, boxes: List[Tuple[List[float], int, Optional[float]]], title: str) -> Image.Image:
    panel = image.convert("RGB").copy()
    draw = ImageDraw.Draw(panel)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    draw.rectangle([0, 0, panel.width, 28], fill=(0, 0, 0))
    draw.text((8, 6), title, fill=(255, 255, 255), font=font)
    for bbox, cid, score in boxes:
        x, y, w, h = bbox
        color = CLASS_COLORS.get(cid, (255, 255, 0))
        draw.rectangle([x, y, x + w, y + h], outline=color, width=max(2, panel.width // 400))
        label = CLASS_NAMES.get(cid, str(cid))
        if score is not None:
            label += f" {score:.2f}"
        draw.text((x, max(30, y - 18)), label, fill=color, font=font)
    return panel


def timed_prediction_start() -> float:
    reset_gpu_memory()
    return time.perf_counter()


def speed_dict(start_time: float, num_images: int) -> dict:
    total_sec = time.perf_counter() - start_time
    return {
        "total_sec": total_sec,
        "end_to_end_total_sec": total_sec,
        "num_images": num_images,
        "fps": num_images / total_sec if total_sec > 0 else 0.0,
        "end_to_end_fps": num_images / total_sec if total_sec > 0 else 0.0,
        "gpu_peak_memory_mb": gpu_peak_memory_mb(),
    }


def merge_speed_and_latency(speed: dict, latency: Optional[dict]) -> dict:
    merged = dict(speed)
    if latency:
        merged.update(latency)
    return merged


def model_latency_stats(latencies_ms: Sequence[float], warmup: int, batch_size: int = 1) -> dict:
    values = np.asarray(latencies_ms, dtype=float)
    if values.size == 0:
        return {
            "model_latency_batch_size": batch_size,
            "model_latency_warmup": warmup,
            "model_latency_images": 0,
            "model_latency_mean_ms": 0.0,
            "model_latency_median_ms": 0.0,
            "model_latency_p95_ms": 0.0,
        }
    return {
        "model_latency_batch_size": batch_size,
        "model_latency_warmup": warmup,
        "model_latency_images": int(values.size),
        "model_latency_mean_ms": float(np.mean(values)),
        "model_latency_median_ms": float(np.median(values)),
        "model_latency_p95_ms": float(np.percentile(values, 95)),
    }
