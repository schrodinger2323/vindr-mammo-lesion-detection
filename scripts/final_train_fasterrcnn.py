"""
Train and evaluate Faster R-CNN ResNet50-FPN for final VinDr-Mammo experiments.

Outputs are saved under:
    /content/drive/MyDrive/vindr_mammo/experiments_final/fasterrcnn_resnet50_fpn_raw_png
or:
    /content/drive/MyDrive/vindr_mammo/experiments_final/fasterrcnn_resnet50_fpn_crop_clahe

The model keeps the torchvision Faster R-CNN training/inference path:
aspect-ratio preserving GeneralizedRCNNTransform, RPN, ROI heads, and its own
NMS. Exported predictions are then evaluated by the common COCO evaluator.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from final_common import (
    CLASS_NAMES,
    SEED,
    build_raw_eval_dataset,
    coco_ann_path,
    display_name,
    ensure_local_dataset,
    finish_common_evaluation,
    load_json,
    make_output_dirs,
    merge_speed_and_latency,
    model_latency_stats,
    plot_training_curves,
    project_root_from_arg,
    seed_everything,
    speed_dict,
    timed_prediction_start,
    torch_device,
    write_json,
    xyxy_to_xywh,
)


MODEL_FAMILY = "fasterrcnn"


def build_dataset_class():
    import torch
    import torch.utils.data
    import albumentations as A
    from pycocotools.coco import COCO
    from torchvision.transforms import functional as TF

    class CocoDetectionDataset(torch.utils.data.Dataset):
        """COCO annotations -> torchvision detection targets.

        No resize is applied here. Faster R-CNN's own transform keeps aspect
        ratio and resizes internally using min_size=800, max_size=1333.
        """

        def __init__(self, dataset_dir: Path, split: str, augment: bool):
            self.dataset_dir = dataset_dir
            self.split = split
            self.augment = augment
            self.coco = COCO(str(coco_ann_path(dataset_dir, split)))
            self.image_ids = sorted(self.coco.imgs.keys())
            self.transform = (
                A.Compose(
                    [
                        A.HorizontalFlip(p=0.5),
                        A.Affine(
                            rotate=(-5.0, 5.0),
                            translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
                            scale=(0.90, 1.10),
                            shear=0.0,
                            fit_output=False,
                            p=1.0,
                        ),
                    ],
                    bbox_params=A.BboxParams(
                        format="pascal_voc",
                        label_fields=["labels", "iscrowd"],
                        min_visibility=0.0,
                    ),
                )
                if augment
                else None
            )

        def __len__(self) -> int:
            return len(self.image_ids)

        def __getitem__(self, idx: int):
            image_id = self.image_ids[idx]
            info = self.coco.imgs[image_id]
            image = Image.open(self.dataset_dir / info["file_name"]).convert("RGB")
            anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=image_id))

            boxes, labels, iscrowd = [], [], []
            for ann in anns:
                x, y, w, h = ann["bbox"]
                boxes.append([x, y, x + w, y + h])
                labels.append(int(ann["category_id"]))
                iscrowd.append(int(ann.get("iscrowd", 0)))

            if self.transform is not None:
                transformed = self.transform(
                    image=np.asarray(image),
                    bboxes=boxes,
                    labels=labels,
                    iscrowd=iscrowd,
                )
                image = Image.fromarray(transformed["image"])
                boxes = [list(map(float, box)) for box in transformed["bboxes"]]
                labels = [int(label) for label in transformed["labels"]]
                iscrowd = [int(flag) for flag in transformed["iscrowd"]]

            valid_boxes, valid_labels, valid_iscrowd, areas = [], [], [], []
            for box, label, crowd in zip(boxes, labels, iscrowd):
                x1, y1, x2, y2 = box
                w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if w <= 1.0 or h <= 1.0:
                    continue
                valid_boxes.append([x1, y1, x2, y2])
                valid_labels.append(label)
                valid_iscrowd.append(crowd)
                areas.append(w * h)

            target = {
                "boxes": torch.as_tensor(valid_boxes, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.as_tensor(valid_labels, dtype=torch.int64),
                "image_id": torch.tensor([image_id], dtype=torch.int64),
                "area": torch.as_tensor(areas, dtype=torch.float32),
                "iscrowd": torch.as_tensor(valid_iscrowd, dtype=torch.int64),
            }
            return TF.to_tensor(image), target

    return CocoDetectionDataset


def collate_fn(batch):
    return tuple(zip(*batch))


def seed_worker(worker_id: int) -> None:
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_model(device):
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights="DEFAULT",
        min_size=800,
        max_size=1333,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(CLASS_NAMES) + 1)

    # Keep torchvision's own inference and NMS, but allow low-score detections
    # to be exported so COCO AP and validation threshold selection have enough
    # score range to work with.
    model.roi_heads.score_thresh = 0.001
    model.roi_heads.detections_per_img = 300
    model.to(device)
    return model


def load_model_for_eval(weights: Path, device):
    import torch

    model = build_model(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()
    return model


def predict_model_to_coco(model, dataset_dir: Path, split: str, out_json: Path, device, batch_size: int) -> dict:
    import torch
    import torch.utils.data
    from pycocotools.coco import COCO
    from torchvision.transforms import functional as TF

    class EvalDataset(torch.utils.data.Dataset):
        def __init__(self, root: Path, split_name: str):
            self.root = root
            self.coco = COCO(str(coco_ann_path(root, split_name)))
            self.image_ids = sorted(self.coco.imgs.keys())

        def __len__(self) -> int:
            return len(self.image_ids)

        def __getitem__(self, idx: int):
            image_id = self.image_ids[idx]
            info = self.coco.imgs[image_id]
            image = Image.open(self.root / info["file_name"]).convert("RGB")
            return TF.to_tensor(image), image_id

    loader = torch.utils.data.DataLoader(
        EvalDataset(dataset_dir, split),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
    )

    predictions = []
    num_images = 0
    model.eval()
    start = timed_prediction_start()
    with torch.no_grad():
        for images, image_ids in loader:
            num_images += len(images)
            outputs = model([img.to(device) for img in images])
            for output, image_id in zip(outputs, image_ids):
                boxes = output["boxes"].detach().cpu().numpy()
                scores = output["scores"].detach().cpu().numpy()
                labels = output["labels"].detach().cpu().numpy().astype(int)
                for box, score, label in zip(boxes, scores, labels):
                    predictions.append(
                        {
                            "image_id": int(image_id),
                            "category_id": int(label),
                            "bbox": [round(float(v), 4) for v in xyxy_to_xywh(box)],
                            "score": round(float(score), 6),
                        }
                    )
    write_json(out_json, predictions)
    return speed_dict(start, num_images)


def benchmark_fasterrcnn_model_latency(
    model,
    dataset_dir: Path,
    split: str,
    out_json: Path,
    device,
    warmup: int = 30,
    max_images: int = 50,
) -> dict:
    import time

    import torch
    from pycocotools.coco import COCO
    from torchvision.transforms import functional as TF

    coco = COCO(str(coco_ann_path(dataset_dir, split)))
    image_ids = sorted(coco.imgs.keys())[:max_images]
    tensors = []
    for image_id in image_ids:
        info = coco.imgs[image_id]
        image = Image.open(dataset_dir / info["file_name"]).convert("RGB")
        tensors.append(TF.to_tensor(image).to(device))

    if not tensors:
        stats = model_latency_stats([], warmup)
        write_json(out_json, stats)
        return stats

    model.eval()
    with torch.no_grad():
        for idx in range(warmup):
            _ = model([tensors[idx % len(tensors)]])
        if getattr(device, "type", "") == "cuda":
            torch.cuda.synchronize(device)

        latencies_ms = []
        for tensor in tensors:
            if getattr(device, "type", "") == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            _ = model([tensor])
            if getattr(device, "type", "") == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

    stats = model_latency_stats(latencies_ms, warmup)
    write_json(out_json, stats)
    return stats


def train_fasterrcnn(dataset_dir: Path, dirs: dict, args, device) -> Path:
    import torch
    import torch.utils.data

    Dataset = build_dataset_class()
    train_ds = Dataset(dataset_dir, "train", augment=True)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=2,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    model = build_model(device)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)

    best_map = -1.0
    best_epoch = 0
    stale_epochs = 0
    log_rows = []
    start_epoch = 1
    checkpoint_path = dirs["weights"] / "last_checkpoint.pt"
    if args.resume:
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            best_map = float(checkpoint.get("best_map", best_map))
            best_epoch = int(checkpoint.get("best_epoch", best_epoch))
            stale_epochs = int(checkpoint.get("stale_epochs", stale_epochs))
            start_epoch = int(checkpoint["epoch"]) + 1
            log_path = dirs["logs"] / "train_log.csv"
            if log_path.exists():
                log_rows = pd.read_csv(log_path).to_dict("records")
            print(f"[train] Resuming from epoch {start_epoch} using {checkpoint_path}")
        else:
            print(f"[train] --resume requested but checkpoint was not found: {checkpoint_path}")

    for epoch in range(start_epoch, 51):
        model.train()
        total_loss = 0.0
        loss_sums = {
            "loss_classifier": 0.0,
            "loss_box_reg": 0.0,
            "loss_objectness": 0.0,
            "loss_rpn_box_reg": 0.0,
        }
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            for key in loss_sums:
                loss_sums[key] += float(loss_dict.get(key, torch.tensor(0.0)).detach().cpu().item())

        scheduler.step()
        torch.save(model.state_dict(), dirs["weights"] / "last.pt")

        val_pred_path = dirs["predictions"] / "val_current.json"
        predict_model_to_coco(model, dataset_dir, "val", val_pred_path, device, batch_size=2)
        from final_common import coco_eval

        val_metrics = coco_eval(
            coco_ann_path(dataset_dir, "val"),
            val_pred_path,
            dirs["metrics"] / "val_current_coco_metrics.json",
        )
        val_map = float(val_metrics["mAP50-95"])
        avg_loss = total_loss / max(1, len(train_loader))
        avg_components = {key: value / max(1, len(train_loader)) for key, value in loss_sums.items()}
        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": avg_loss,
                **avg_components,
                "val_mAP50-95": val_map,
                "val_mAP50": val_metrics["mAP50"],
                "val_AP75": val_metrics["AP75"],
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        pd.DataFrame(log_rows).to_csv(dirs["logs"] / "train_log.csv", index=False)
        print(
            f"epoch {epoch:03d}/050 "
            f"loss={avg_loss:.4f} val_mAP50-95={val_map:.4f} val_mAP50={val_metrics['mAP50']:.4f}"
        )

        should_stop = False
        if val_map > best_map:
            best_map = val_map
            best_epoch = epoch
            stale_epochs = 0
            torch.save(model.state_dict(), dirs["weights"] / "best.pt")
        else:
            stale_epochs += 1
            if stale_epochs >= 10:
                print("[train] Early stopping: validation mAP50-95 did not improve for 10 epochs.")
                should_stop = True

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_map": best_map,
                "best_epoch": best_epoch,
                "stale_epochs": stale_epochs,
            },
            checkpoint_path,
        )
        if should_stop:
            break

    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(dirs["logs"] / "train_log.csv", index=False)
    plot_training_curves(dirs["logs"] / "train_log.csv", dirs["figures"] / "training_loss_val_map_curves.png", args.title)
    write_json(
        dirs["metrics"] / "checkpoint_selection.json",
        {
            "selection_metric": "validation mAP50-95",
            "best_epoch": best_epoch,
            "best_validation_mAP50-95": best_map,
            "max_epochs": 50,
            "patience": 10,
        },
    )
    return dirs["weights"] / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Final Faster R-CNN VinDr-Mammo trainer")
    parser.add_argument("--variant", choices=["raw", "crop_clahe"], default="raw")
    parser.add_argument("--project-root", default="/content/drive/MyDrive/vindr_mammo")
    parser.add_argument("--work-root", default="/content/vindr_mammo_final_work")
    parser.add_argument("--device", default="0")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    seed_everything(SEED)
    project_root = project_root_from_arg(args.project_root)
    work_root = Path(args.work_root)
    dataset_dir = ensure_local_dataset(project_root, args.variant, work_root)
    eval_dataset_dir = build_raw_eval_dataset(project_root, args.variant, work_root, dataset_dir)
    dirs = make_output_dirs(project_root, MODEL_FAMILY, args.variant, overwrite=args.overwrite)
    args.title = display_name(MODEL_FAMILY, args.variant)
    device = torch_device(args.device)

    best_weights = train_fasterrcnn(dataset_dir, dirs, args, device)
    model = load_model_for_eval(best_weights, device)
    val_speed = predict_model_to_coco(model, dataset_dir, "val", dirs["predictions"] / "val_predictions.json", device, 2)
    test_speed = predict_model_to_coco(model, dataset_dir, "test", dirs["predictions"] / "test_predictions.json", device, 2)
    test_latency = benchmark_fasterrcnn_model_latency(
        model,
        dataset_dir,
        "test",
        dirs["metrics"] / "test_model_latency.json",
        device,
    )
    test_speed = merge_speed_and_latency(test_speed, test_latency)
    finish_common_evaluation(MODEL_FAMILY, args.variant, dataset_dir, eval_dataset_dir, dirs, val_speed, test_speed)
    print(f"[done] {args.title} outputs saved to: {dirs['run']}")


if __name__ == "__main__":
    main()
