# Model Card

## Project

This repository compares object detection pipelines for two VinDr-Mammo finding categories:

- Mass
- Suspicious Calcification

The evaluated detectors are YOLOv8s and Faster R-CNN ResNet50-FPN on a fixed study-level subset.

## Intended Use

The code and aggregate results are intended for research, reproducibility, and educational review. They are not intended for clinical diagnosis, screening, triage, treatment planning, or any other medical decision-making workflow.

## Dataset

The experiments use a focused two-class subset derived from VinDr-Mammo. The original medical images are not redistributed in this repository. Access to the source data requires accepting the official PhysioNet data-use agreement.

The final subset contains:

- 510 studies
- 2,040 images
- 927 Raw PNG primary bounding boxes
- Study-level train, validation, and test splits

All mammographic views from the same study are kept within the same split to reduce leakage risk.

## Model Selection

Model architecture selection is based only on validation mAP50-95 from the completed Raw PNG experiments. Confidence threshold selection is based only on validation Macro F1. Test results are used only after these choices are fixed.

## Evaluation

All exported predictions are evaluated through a shared COCO evaluation path. Crop+CLAHE predictions are mapped back to Raw image coordinates before comparison against the common Raw COCO ground truth.

The main aggregate result is:

- Best test mAP50-95: Faster R-CNN ResNet50-FPN + Crop+CLAHE, 0.1583

See `docs/RESULTS.md` and `results/metrics/` for the full aggregate tables.

## Limitations

- The subset is not the complete VinDr-Mammo dataset.
- Only two finding categories are modeled.
- YOLOv8s Crop+CLAHE was not completed in the final experiment set.
- Six Suspicious Calcification boxes did not remain valid after the Crop+CLAHE annotation audit.
- No independent external dataset was used.
- Results come from one fixed split and one seed rather than repeated cross-validation.
- These models are not clinically validated.

