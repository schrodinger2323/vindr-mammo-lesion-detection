"""
Combine finished final experiments and create comparison figures.

This script does not invent metrics. It only reads existing outputs under:
    vindr_mammo/experiments_final/[model_name]
or compatible local outputs under:
    vindr_mammo/runs/[model_name]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from final_common import (
    CLASS_NAMES,
    EXPERIMENT_ROOT_NAME,
    coco_ann_path,
    display_name,
    draw_boxes,
    experiment_name,
    find_prepared_dataset,
    image_identity_set,
    load_json,
    project_root_from_arg,
)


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


def metric_csv_candidates(project_root: Path, model_family: str, variant: str) -> list[Path]:
    """Return canonical final paths first, followed by older local run layouts."""
    run_name = experiment_name(model_family, variant)
    names = [run_name] + LEGACY_RUN_NAMES.get((model_family, variant), [])
    candidates = []
    for root_name in [EXPERIMENT_ROOT_NAME, "runs"]:
        for name in names:
            run_dir = project_root / root_name / name
            candidates.extend([run_dir / "metrics" / "test_metrics.csv", run_dir / "test_metrics.csv"])
    return list(dict.fromkeys(candidates))


def prediction_candidates(project_root: Path, model_family: str, variant: str, filename: str) -> list[Path]:
    run_name = experiment_name(model_family, variant)
    names = [run_name] + LEGACY_RUN_NAMES.get((model_family, variant), [])
    candidates = []
    for root_name in [EXPERIMENT_ROOT_NAME, "runs"]:
        for name in names:
            run_dir = project_root / root_name / name
            candidates.extend([run_dir / "predictions" / filename, run_dir / filename])
    return list(dict.fromkeys(candidates))


def first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def has_any_metric_table(project_root: Path) -> bool:
    for model_family, variant in RUN_SPECS:
        if first_existing(metric_csv_candidates(project_root, model_family, variant)) is not None:
            return True
    return False


def resolve_results_project_root(project_root: Path) -> Path:
    """Prefer a root that actually contains completed metric outputs."""
    candidates = [
        project_root,
        Path("/content/drive/MyDrive/vindr_mammo"),
        Path("/content/vindr_mammo"),
        Path.cwd(),
        Path.cwd() / "vindr_mammo",
    ]
    for candidate in dict.fromkeys(candidates):
        if has_any_metric_table(candidate):
            if candidate != project_root:
                print(f"[info] Using detected project root with metrics: {candidate}")
            return candidate
    return project_root


def normalise_metric_table(df: pd.DataFrame, model_family: str, variant: str, csv_path: Path) -> pd.DataFrame:
    df = df.copy()
    canonical_name = experiment_name(model_family, variant)
    if "experiment" not in df.columns:
        df.insert(0, "experiment", canonical_name)
    else:
        df["experiment"] = df["experiment"].fillna(canonical_name)
    if "source_metrics_path" not in df.columns:
        df["source_metrics_path"] = str(csv_path)

    numeric_defaults = [
        "AP75",
        "AP_small",
        "AP_medium",
        "AP_large",
        "model_latency_mean_ms",
        "model_latency_median_ms",
        "model_latency_p95_ms",
        "end_to_end_fps",
        "fps",
        "gpu_peak_memory_mb",
    ]
    for column in numeric_defaults:
        if column not in df.columns:
            df[column] = np.nan
    return df


def available_metric_tables(project_root: Path, allow_missing: bool = False) -> pd.DataFrame:
    tables = []
    missing_runs = []
    for model_family, variant in RUN_SPECS:
        run_name = experiment_name(model_family, variant)
        csv_path = first_existing(metric_csv_candidates(project_root, model_family, variant))
        if csv_path is not None:
            tables.append(normalise_metric_table(pd.read_csv(csv_path), model_family, variant, csv_path))
        else:
            missing_runs.append(run_name)
    if missing_runs and not allow_missing:
        checked = []
        for model_family, variant in RUN_SPECS:
            checked.extend(str(path) for path in metric_csv_candidates(project_root, model_family, variant))
        raise FileNotFoundError(
            "Missing experiment results:\n"
            + "\n".join(missing_runs)
            + "\n\nChecked metric paths:\n"
            + "\n".join(checked)
        )
    if not tables:
        raise FileNotFoundError(
            f"No test_metrics.csv files found under {project_root / EXPERIMENT_ROOT_NAME} or {project_root / 'runs'}"
        )
    return pd.concat(tables, ignore_index=True)


def plot_map_comparison(df: pd.DataFrame, out_png: Path) -> None:
    import matplotlib.pyplot as plt

    all_df = df[df["class"] == "all"].copy()
    all_df = all_df.sort_values("mAP50-95", ascending=False)
    x = np.arange(len(all_df))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, all_df["mAP50"], width, label="mAP50")
    ax.bar(x + width / 2, all_df["mAP50-95"], width, label="mAP50-95")
    ax.set_xticks(x)
    ax.set_xticklabels(all_df["model"], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("COCO AP")
    ax.set_title("Final model comparison on matched test images")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_class_ap_comparison(df: pd.DataFrame, out_png: Path) -> None:
    import matplotlib.pyplot as plt

    class_df = df[df["class"].isin(CLASS_NAMES.values())].copy()
    if class_df.empty:
        return
    pivot = class_df.pivot_table(index="model", columns="class", values="mAP50-95", aggfunc="first")
    pivot = pivot.reindex(df[df["class"] == "all"].sort_values("mAP50-95", ascending=False)["model"].tolist())
    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Class AP50-95")
    ax.set_title("Class-based AP50-95 on matched test images")
    ax.legend(title="Class")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    ax.figure.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def prediction_lookup(project_root: Path):
    """Return available model predictions keyed by original image identity."""
    lookups = []
    for model_family, variant in RUN_SPECS:
        run_name = experiment_name(model_family, variant)
        run_dir = project_root / EXPERIMENT_ROOT_NAME / run_name
        pred_path = first_existing(prediction_candidates(project_root, model_family, variant, "test_predictions.json"))
        summary_path = first_existing(
            [
                run_dir / "metrics" / "summary.json",
                run_dir / "summary.json",
                project_root / "runs" / run_name / "metrics" / "summary.json",
                project_root / "runs" / run_name / "summary.json",
                *[
                    candidate
                    for legacy_name in LEGACY_RUN_NAMES.get((model_family, variant), [])
                    for candidate in [
                        project_root / "runs" / legacy_name / "metrics" / "summary.json",
                        project_root / "runs" / legacy_name / "summary.json",
                    ]
                ],
            ]
        )
        if pred_path is None or summary_path is None:
            continue

        dataset_dir = find_prepared_dataset(project_root, variant)
        coco_data = load_json(coco_ann_path(dataset_dir, "test"))
        image_by_id = {int(img["id"]): img for img in coco_data["images"]}
        identity_by_id = {
            int(img["id"]): str(img.get("original_image_id") or Path(img["file_name"]).stem)
            for img in coco_data["images"]
        }
        threshold = float(load_json(summary_path)["confidence_threshold"])
        preds_by_identity = {}
        for pred in load_json(pred_path):
            if float(pred["score"]) < threshold:
                continue
            identity = identity_by_id[int(pred["image_id"])]
            preds_by_identity.setdefault(identity, []).append(pred)
        lookups.append(
            {
                "model_family": model_family,
                "variant": variant,
                "title": display_name(model_family, variant),
                "dataset_dir": dataset_dir,
                "image_by_id": image_by_id,
                "identity_by_id": identity_by_id,
                "preds_by_identity": preds_by_identity,
            }
        )
    return lookups


def make_qualitative_panel(project_root: Path, out_png: Path, max_images: int) -> None:
    raw_dir = find_prepared_dataset(project_root, "raw")
    raw_coco = load_json(coco_ann_path(raw_dir, "test"))
    raw_image_by_identity = {
        str(img.get("original_image_id") or Path(img["file_name"]).stem): img for img in raw_coco["images"]
    }
    raw_anns_by_identity = {}
    raw_image_by_id = {int(img["id"]): img for img in raw_coco["images"]}
    for ann in raw_coco["annotations"]:
        img = raw_image_by_id[int(ann["image_id"])]
        identity = str(img.get("original_image_id") or Path(img["file_name"]).stem)
        raw_anns_by_identity.setdefault(identity, []).append(ann)

    model_lookups = prediction_lookup(project_root)
    identities = [identity for identity in raw_image_by_identity if identity in raw_anns_by_identity]
    rng = np.random.default_rng(42)
    if identities:
        identities = rng.choice(identities, size=min(max_images, len(identities)), replace=False).tolist()
    if not identities or not model_lookups:
        return

    thumb_w = 340
    rows = []
    for identity in identities:
        raw_info = raw_image_by_identity[identity]
        raw_img = Image.open(raw_dir / raw_info["file_name"]).convert("RGB")
        ratio = thumb_w / raw_img.width
        thumb_h = int(raw_img.height * ratio)
        raw_thumb = raw_img.resize((thumb_w, thumb_h))

        def scale_raw(box):
            return [box[0] * ratio, box[1] * ratio, box[2] * ratio, box[3] * ratio]

        gt_boxes = [(scale_raw(ann["bbox"]), int(ann["category_id"]), None) for ann in raw_anns_by_identity[identity]]
        panels = [draw_boxes(raw_thumb, gt_boxes, "Ground truth Raw")]

        for lookup in model_lookups:
            # Display each model on the exact input representation it used.
            img_info = None
            for image_id, item_identity in lookup["identity_by_id"].items():
                if item_identity == identity:
                    img_info = lookup["image_by_id"][image_id]
                    break
            if img_info is None:
                continue
            image = Image.open(lookup["dataset_dir"] / img_info["file_name"]).convert("RGB")
            ratio_model = thumb_w / image.width
            thumb = image.resize((thumb_w, int(image.height * ratio_model)))

            def scale_model(box):
                return [box[0] * ratio_model, box[1] * ratio_model, box[2] * ratio_model, box[3] * ratio_model]

            pred_boxes = [
                (scale_model(pred["bbox"]), int(pred["category_id"]), float(pred["score"]))
                for pred in lookup["preds_by_identity"].get(identity, [])[:20]
            ]
            panels.append(draw_boxes(thumb, pred_boxes, lookup["title"]))

        row_h = max(panel.height for panel in panels)
        row = Image.new("RGB", (thumb_w * len(panels), row_h), (255, 255, 255))
        for idx, panel in enumerate(panels):
            row.paste(panel, (idx * thumb_w, 0))
        rows.append(row)

    canvas = Image.new("RGB", (max(row.width for row in rows), sum(row.height for row in rows)), (255, 255, 255))
    y = 0
    for row in rows:
        canvas.paste(row, (0, y))
        y += row.height
    canvas.save(out_png)


def write_readme_summary(df: pd.DataFrame, out_md: Path) -> None:
    all_df = df[df["class"] == "all"].sort_values("mAP50-95", ascending=False)
    macro_by_experiment = df[df["class"] == "macro"].set_index("experiment")
    best = all_df.iloc[0]
    lines = [
        "## Final VinDr-Mammo Result Summary",
        "",
        "These values are read from completed experiment outputs only.",
        "",
        f"Highest test mAP50-95 among evaluated experiments: **{best['model']}** "
        f"({best['mAP50-95']:.4f}).",
        "",
        "| Model | mAP50-95 | mAP50 | AP75 | AP small | AP medium | AP large | Macro P | Macro R | Macro F1 | Micro P | Micro R | Micro F1 | Model latency mean ms | Model latency median ms | Model latency p95 ms | End-to-end throughput FPS | GPU MB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(value, digits: int = 4) -> str:
        if pd.isna(value):
            return "NA"
        return f"{float(value):.{digits}f}"

    for _, row in all_df.iterrows():
        macro = macro_by_experiment.loc[row["experiment"]] if row["experiment"] in macro_by_experiment.index else row
        lines.append(
            f"| {row['model']} | {fmt(row['mAP50-95'])} | {fmt(row['mAP50'])} | {fmt(row['AP75'])} | "
            f"{fmt(row['AP_small'])} | {fmt(row['AP_medium'])} | {fmt(row['AP_large'])} | "
            f"{fmt(macro['precision'])} | {fmt(macro['recall'])} | {fmt(macro['f1'])} | "
            f"{fmt(row['precision'])} | {fmt(row['recall'])} | {fmt(row['f1'])} | "
            f"{fmt(row.get('model_latency_mean_ms'), 2)} | {fmt(row.get('model_latency_median_ms'), 2)} | "
            f"{fmt(row.get('model_latency_p95_ms'), 2)} | {fmt(row.get('end_to_end_fps', row.get('fps')), 2)} | "
            f"{fmt(row['gpu_peak_memory_mb'], 0)} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare final VinDr-Mammo experiments")
    parser.add_argument("--project-root", default="/content/drive/MyDrive/vindr_mammo")
    parser.add_argument("--qualitative-images", type=int, default=6)
    parser.add_argument("--allow-missing", action="store_true", help="Compare available completed runs.")
    parser.add_argument("--require-all", action="store_true", help="Fail unless all final run specs are present.")
    args = parser.parse_args()

    project_root = resolve_results_project_root(project_root_from_arg(args.project_root))
    out_dir = project_root / EXPERIMENT_ROOT_NAME / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = available_metric_tables(project_root, allow_missing=args.allow_missing or not args.require_all)
    df.to_csv(out_dir / "all_models_test_metrics.csv", index=False)
    plot_map_comparison(df, out_dir / "comparison_mAP50_mAP50-95.png")
    plot_class_ap_comparison(df, out_dir / "comparison_class_AP50-95.png")
    make_qualitative_panel(project_root, out_dir / "qualitative_gt_and_model_predictions.png", args.qualitative_images)
    write_readme_summary(df, out_dir / "README_RESULT_SUMMARY.md")
    print(f"[done] Comparison outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
