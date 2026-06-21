"""
Train and evaluate YOLOv8s for the final VinDr-Mammo experiments.

Outputs are saved under:
    /content/drive/MyDrive/vindr_mammo/experiments_final/yolov8s_raw_png
or:
    /content/drive/MyDrive/vindr_mammo/experiments_final/yolov8s_crop_clahe

This script keeps YOLO's own training, letterbox resize, loss, inference, and
NMS behavior. Only exported validation/test predictions are evaluated with the
shared COCO evaluator in final_common.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from final_common import (
    SEED,
    build_raw_eval_dataset,
    coco_ann_path,
    copy_file,
    display_name,
    ensure_local_dataset,
    finish_common_evaluation,
    image_name_to_id,
    load_json,
    make_output_dirs,
    merge_speed_and_latency,
    model_latency_stats,
    plot_training_curves,
    project_root_from_arg,
    seed_everything,
    speed_dict,
    timed_prediction_start,
    write_json,
    xyxy_to_xywh,
)


MODEL_FAMILY = "yolov8s"


def train_yolov8s(dataset_dir: Path, dirs: dict, args) -> Path:
    from ultralytics import YOLO

    model = YOLO("yolov8s.pt")  # COCO pretrained weights.
    model.train(
        data=str(dataset_dir / "data_final.yaml"),
        imgsz=640,
        epochs=100,
        patience=20,
        batch=args.batch,
        seed=SEED,
        deterministic=True,
        project=str(dirs["run"] / "ultralytics_train"),
        name="run",
        exist_ok=True,
        pretrained=True,
        plots=True,
        val=True,
        device=args.device,
        # Light train-only augmentation. Ultralytics applies every geometric
        # transform to image and boxes together, so boxes stay synchronized.
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        fliplr=0.5,
        flipud=0.0,
        degrees=5.0,
        translate=0.05,
        scale=0.10,
        shear=0.0,
        perspective=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
    )

    train_dir = Path(model.trainer.save_dir)
    results_csv = train_dir / "results.csv"
    selected_source = Path(getattr(model.trainer, "best", None) or train_dir / "weights" / "best.pt")
    best_epoch = None
    best_map = None

    if results_csv.exists():
        df = pd.read_csv(results_csv)
        df.columns = [c.strip() for c in df.columns]
        map_cols = [c for c in df.columns if "mAP50-95" in c]
        if map_cols:
            map_col = map_cols[0]
            best_idx = int(df[map_col].astype(float).idxmax())
            best_epoch = int(df.loc[best_idx, "epoch"])
            best_map = float(df.loc[best_idx, map_col])

    copy_file(selected_source, dirs["weights"] / "best.pt")
    copy_file(train_dir / "weights" / "last.pt", dirs["weights"] / "last.pt")
    copy_file(results_csv, dirs["logs"] / "train_log.csv")
    plot_training_curves(dirs["logs"] / "train_log.csv", dirs["figures"] / "training_loss_val_map_curves.png", args.title)
    write_json(
        dirs["metrics"] / "checkpoint_selection.json",
        {
            "selection_metric": "validation mAP50-95",
            "best_epoch": best_epoch,
            "best_validation_mAP50-95": best_map,
            "selected_checkpoint_source": str(selected_source),
        },
    )
    return dirs["weights"] / "best.pt"


def predict_yolo_to_coco(weights: Path, dataset_dir: Path, split: str, out_json: Path, device: str) -> dict:
    from ultralytics import YOLO

    coco_data = load_json(coco_ann_path(dataset_dir, split))
    name_to_id = image_name_to_id(coco_data)
    image_dir = dataset_dir / "images" / split
    model = YOLO(str(weights))

    predictions = []
    num_images = 0
    start = timed_prediction_start()
    results = model.predict(
        source=str(image_dir),
        imgsz=640,
        conf=0.001,
        iou=0.7,
        max_det=300,
        device=device,
        stream=True,
        verbose=False,
    )
    for result in results:
        num_images += 1
        image_id = name_to_id[Path(result.path).name]
        if result.boxes is None:
            continue
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        for box, score, cls_id in zip(boxes, scores, classes):
            predictions.append(
                {
                    "image_id": int(image_id),
                    "category_id": int(cls_id) + 1,  # YOLO 0/1 -> COCO 1/2.
                    "bbox": [round(float(v), 4) for v in xyxy_to_xywh(box)],
                    "score": round(float(score), 6),
                }
            )
    write_json(out_json, predictions)
    return speed_dict(start, num_images)


def benchmark_yolo_model_latency(
    weights: Path,
    dataset_dir: Path,
    split: str,
    out_json: Path,
    device_arg: str,
    warmup: int = 30,
    max_images: int = 50,
) -> dict:
    import time

    import numpy as np
    import torch
    from PIL import Image
    from ultralytics import YOLO

    if device_arg == "cpu" or not torch.cuda.is_available():
        device = torch.device("cpu")
    elif str(device_arg).startswith("cuda"):
        device = torch.device(device_arg)
    else:
        device = torch.device(f"cuda:{device_arg}")

    image_dir = dataset_dir / "images" / split
    image_paths = sorted(image_dir.glob("*.png"))[:max_images]
    model = YOLO(str(weights))
    model.model.to(device)
    model.model.eval()

    tensors = []
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB").resize((640, 640))
        arr = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        tensors.append(torch.from_numpy(arr).unsqueeze(0).to(device))

    if not tensors:
        stats = model_latency_stats([], warmup)
        write_json(out_json, stats)
        return stats

    with torch.no_grad():
        for idx in range(warmup):
            _ = model.model(tensors[idx % len(tensors)])
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        latencies_ms = []
        for tensor in tensors:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            _ = model.model(tensor)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

    stats = model_latency_stats(latencies_ms, warmup)
    write_json(out_json, stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Final YOLOv8s VinDr-Mammo trainer")
    parser.add_argument("--variant", choices=["raw", "crop_clahe"], default="raw")
    parser.add_argument("--project-root", default="/content/drive/MyDrive/vindr_mammo")
    parser.add_argument("--work-root", default="/content/vindr_mammo_final_work")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    seed_everything(SEED)
    project_root = project_root_from_arg(args.project_root)
    work_root = Path(args.work_root)
    dataset_dir = ensure_local_dataset(project_root, args.variant, work_root)
    eval_dataset_dir = build_raw_eval_dataset(project_root, args.variant, work_root, dataset_dir)
    dirs = make_output_dirs(project_root, MODEL_FAMILY, args.variant, overwrite=args.overwrite)
    args.title = display_name(MODEL_FAMILY, args.variant)

    best_weights = train_yolov8s(dataset_dir, dirs, args)
    val_speed = predict_yolo_to_coco(best_weights, dataset_dir, "val", dirs["predictions"] / "val_predictions.json", args.device)
    test_speed = predict_yolo_to_coco(
        best_weights, dataset_dir, "test", dirs["predictions"] / "test_predictions.json", args.device
    )
    test_latency = benchmark_yolo_model_latency(
        best_weights,
        dataset_dir,
        "test",
        dirs["metrics"] / "test_model_latency.json",
        args.device,
    )
    test_speed = merge_speed_and_latency(test_speed, test_latency)
    finish_common_evaluation(MODEL_FAMILY, args.variant, dataset_dir, eval_dataset_dir, dirs, val_speed, test_speed)
    print(f"[done] {args.title} outputs saved to: {dirs['run']}")


if __name__ == "__main__":
    main()
