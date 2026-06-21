"""
Run Crop+CLAHE with the best Raw model from the first two experiments.

The choice is made only from validation mAP50-95 produced by the common COCO
evaluator:
  experiments_final/yolov8s_raw_png/metrics/summary.json
  experiments_final/fasterrcnn_resnet50_fpn_raw_png/metrics/summary.json

The test split is never used for this decision.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from final_common import EXPERIMENT_ROOT_NAME, load_json, project_root_from_arg


RAW_RUNS = {
    "yolov8s": "yolov8s_raw_png",
    "fasterrcnn": "fasterrcnn_resnet50_fpn_raw_png",
}


def validation_map(project_root: Path, run_name: str) -> float:
    summary_path = project_root / EXPERIMENT_ROOT_NAME / run_name / "metrics" / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing raw summary: {summary_path}")
    summary = load_json(summary_path)
    return float(summary["validation_coco_metrics"]["mAP50-95"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run best Raw model on Crop+CLAHE")
    parser.add_argument("--project-root", default="/content/drive/MyDrive/vindr_mammo")
    parser.add_argument("--work-root", default="/content/vindr_mammo_final_work")
    parser.add_argument("--device", default="0")
    parser.add_argument("--yolo-batch", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    project_root = project_root_from_arg(args.project_root)
    scores = {model: validation_map(project_root, run_name) for model, run_name in RAW_RUNS.items()}
    best_model = max(scores, key=scores.get)
    print("[select] Raw validation mAP50-95:")
    for model, score in scores.items():
        print(f"  {model}: {score:.6f}")
    print(f"[select] Crop+CLAHE will use: {best_model}")

    script_dir = Path(__file__).resolve().parent
    if best_model == "yolov8s":
        command = [
            sys.executable,
            str(script_dir / "final_train_yolov8s.py"),
            "--variant",
            "crop_clahe",
            "--project-root",
            args.project_root,
            "--work-root",
            args.work_root,
            "--device",
            args.device,
            "--batch",
            str(args.yolo_batch),
        ]
    else:
        command = [
            sys.executable,
            str(script_dir / "final_train_fasterrcnn.py"),
            "--variant",
            "crop_clahe",
            "--project-root",
            args.project_root,
            "--work-root",
            args.work_root,
            "--device",
            args.device,
        ]
    if args.overwrite:
        command.append("--overwrite")
    subprocess.check_call(command)


if __name__ == "__main__":
    main()
