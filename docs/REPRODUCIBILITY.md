# Reproducibility Checklist

## Before running

- [ ] Accept the VinDr-Mammo PhysioNet agreement.
- [ ] Set the notebook project root.
- [ ] Verify that the expected metadata CSV files are available.
- [ ] Use a CUDA-compatible PyTorch installation.

## Dataset

- [ ] Run the subset-selection notebook.
- [ ] Confirm 510 selected studies and 2,040 images.
- [ ] Confirm the study-level split: 356 / 77 / 77 studies.
- [ ] Validate every DICOM with `pydicom`.
- [ ] Generate Raw PNG and Crop+CLAHE variants.
- [ ] Confirm that Raw and Crop split identity sets match.
- [ ] Inspect EDA reports and transformation logs.

## Training

- [ ] Train YOLOv8s Raw.
- [ ] Train Faster R-CNN Raw.
- [ ] Select the best Raw architecture using validation mAP50-95.
- [ ] Run the selected architecture on Crop+CLAHE.
- [ ] Do not inspect test results during model or threshold selection.

## Evaluation

- [ ] Export validation and test predictions at a low score threshold.
- [ ] Map Crop predictions back to Raw coordinates.
- [ ] Select confidence threshold on validation Macro F1.
- [ ] Run common COCO evaluation.
- [ ] Generate PR, FROC, confusion matrix, and latency outputs.
- [ ] Run the comparison script.

## Publication / GitHub

- [ ] Remove absolute local paths from CSV files.
- [ ] Exclude DICOMs, converted mammograms, labels, checkpoints, and prediction images.
- [ ] Include aggregate metrics and non-patient figures only.
- [ ] Replace `<github-username>` in README after repository creation.
- [ ] Review the dataset agreement before publishing any qualitative medical image.
