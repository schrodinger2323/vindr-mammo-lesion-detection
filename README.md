# VinDr-Mammo Lesion Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-object%20detection-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

Object detection of **Mass** and **Suspicious Calcification** findings in VinDr-Mammo mammograms using **YOLOv8s** and **Faster R-CNN ResNet50-FPN**. The repository documents the complete workflow: study-level subset selection, DICOM download and validation, Raw PNG conversion, Crop+CLAHE preprocessing, model training, common COCO evaluation, and result visualization.

> **Data availability:** VinDr-Mammo images are not redistributed in this repository. Access requires accepting the official PhysioNet data-use agreement. See [Data access and licensing](#data-access-and-licensing).

## Highlights

- Study-level train/validation/test split to prevent leakage across the four mammographic views of one examination.
- Positive, hard-negative, and normal-negative study sampling.
- Two input variants: **Raw PNG** and **breast crop + CLAHE**.
- Native training and inference pipelines retained for both detector families.
- Common `pycocotools` COCO evaluator for all exported predictions.
- Model architecture selected with **validation mAP50-95 only**.
- Confidence threshold selected with **validation Macro F1 only**.
- Crop+CLAHE predictions mapped back to Raw image coordinates before common test evaluation.

## Experimental workflow

![Experimental workflow](results/figures/experimental_pipeline.png)

## Dataset

The original VinDr-Mammo release contains **5,000 studies and 20,000 full-field digital mammography images**, with four standard views per study. This project uses a focused two-class subset:

- 340 target-positive studies
- 85 hard-negative studies
- 85 normal-negative studies
- **510 studies / 2,040 images in total**

Target classes:

1. `Mass`
2. `Suspicious Calcification`

### Study-level split

| Split | Studies | Images | Positive images | Negative images | Raw boxes |
|---|---:|---:|---:|---:|---:|
| Train | 356 | 1,424 | 487 | 937 | 665 |
| Validation | 77 | 308 | 104 | 204 | 132 |
| Test | 77 | 308 | 95 | 213 | 130 |
| **Total** | **510** | **2,040** | **686** | **1,354** | **927** |

All views belonging to the same study remain in exactly one split. Detailed selection and annotation rules are documented in [`docs/DATASET.md`](docs/DATASET.md).

## Compared experiments

| Experiment | Detector | Input variant | Status |
|---|---|---|---|
| E1 | YOLOv8s | Raw PNG | Completed |
| E2 | Faster R-CNN ResNet50-FPN | Raw PNG | Completed |
| E3 | Faster R-CNN ResNet50-FPN | Crop+CLAHE | Completed |
| E4 | YOLOv8s | Crop+CLAHE | Not run; listed as future work |

The architecture used for E3 was selected from E1 and E2 using validation mAP50-95. The test split was not used for architecture selection.

## Key test results

| Model | mAP50-95 | mAP50 | AP75 | Macro F1 | Mean latency | End-to-end FPS |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8s + Raw PNG | 0.0939 | 0.2028 | 0.0603 | 0.2243 | **10.46 ms** | **20.54** |
| Faster R-CNN + Raw PNG | 0.1565 | 0.3276 | 0.1273 | 0.3275 | 118.18 ms | 6.08 |
| **Faster R-CNN + Crop+CLAHE** | **0.1583** | **0.3555** | **0.1327** | **0.3782** | 102.13 ms | 8.24 |

The best overall mAP50-95 was obtained by **Faster R-CNN + Crop+CLAHE**. YOLOv8s provided the strongest speed and memory efficiency.

![Overall detection metrics](results/figures/overall_detection_metrics.png)

### Preprocessing impact

For Faster R-CNN, Crop+CLAHE changed the main results as follows:

- mAP50: `0.3276 → 0.3555`
- Macro F1: `0.3275 → 0.3782`
- Suspicious Calcification mAP50: `0.1747 → 0.2625`
- Mean model latency: `118.18 ms → 102.13 ms`
- End-to-end throughput: `6.08 FPS → 8.24 FPS`

![Preprocessing impact](results/figures/preprocessing_impact_fasterrcnn.png)

![Per-class mAP50](results/figures/per_class_map50.png)

> `AP_small`, `AP_medium`, and `AP_large` follow the COCO bounding-box area definitions. They do not represent clinically measured lesion diameters.

## Repository structure

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── DATA_LICENSE_NOTICE.md
├── requirements.txt
├── environment.yml
├── notebooks/
│   └── 01_subset_selection_and_download.ipynb
├── scripts/
│   ├── final_common.py
│   ├── final_train_yolov8s.py
│   ├── final_train_fasterrcnn.py
│   ├── final_run_best_crop_clahe.py
│   ├── final_compare_experiments.py
│   └── generate_all_paper_visuals.py
├── configs/
├── docs/
├── results/
│   ├── metrics/
│   ├── eda/
│   └── figures/
└── presentation/
```

## Installation

### Option A — pip / virtual environment

```bash
git clone https://github.com/<github-username>/vindr-mammo-lesion-detection
cd vindr-mammo-lesion-detection

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the PyTorch build appropriate for your CUDA version when the generic pip resolver is not suitable. Refer to the official PyTorch installation selector.

### Option B — Conda

```bash
conda env create -f environment.yml
conda activate vindr-mammo-detection
```

## Data access and licensing

1. Open the official VinDr-Mammo page on PhysioNet.
2. Complete the required credentialing and data-use agreement.
3. Download the dataset metadata and the image files needed by the selected subset.
4. Do **not** commit DICOM files, converted mammograms, labels derived from restricted data, or patient-level outputs to a public repository unless the data license explicitly permits redistribution.

Official dataset page:

- <https://physionet.org/content/vindr-mammo/1.0.0/>

Dataset article:

- Nguyen et al., *VinDr-Mammo: A large-scale benchmark dataset for computer-aided diagnosis in full-field digital mammography*, Scientific Data, 2023.

See [`DATA_LICENSE_NOTICE.md`](DATA_LICENSE_NOTICE.md) and [`docs/DATASET.md`](docs/DATASET.md).

## Dataset preparation

The full subset selection and download workflow is provided as a Colab-oriented notebook:

```text
notebooks/01_subset_selection_and_download.ipynb
```

The notebook performs:

1. metadata and annotation loading,
2. target-positive / hard-negative / normal-negative study identification,
3. stratified study-level split,
4. subset manifest and URL generation,
5. DICOM download and integrity validation,
6. Raw PNG generation,
7. YOLO and COCO annotation export,
8. breast-region crop and CLAHE generation,
9. transformation-log validation and EDA.

Prepared dataset directories expected by the training scripts:

```text
<PROJECT_ROOT>/dataset/prepared_datasets/
├── target2class_subset_v2_medium_balanced_raw_png_2class/
└── target2class_subset_v2_medium_balanced_crop_clahe_2class/
```

See [`docs/PREPROCESSING.md`](docs/PREPROCESSING.md) for exact processing rules.

## Training

Set the project root to the directory that contains `dataset/` and will receive `experiments_final/`.

### YOLOv8s on Raw PNG

```bash
python scripts/final_train_yolov8s.py   --variant raw   --project-root /content/drive/MyDrive/vindr_mammo   --work-root /content/vindr_mammo_final_work   --batch 8   --device 0
```

### Faster R-CNN on Raw PNG

```bash
python scripts/final_train_fasterrcnn.py   --variant raw   --project-root /content/drive/MyDrive/vindr_mammo   --work-root /content/vindr_mammo_final_work   --device 0
```

### Run the best Raw architecture on Crop+CLAHE

```bash
python scripts/final_run_best_crop_clahe.py   --project-root /content/drive/MyDrive/vindr_mammo   --work-root /content/vindr_mammo_final_work   --device 0
```

This script compares the completed Raw validation mAP50-95 values and launches the selected detector on Crop+CLAHE. The test split is not used in this choice.

## Evaluation and comparison

Each training script exports low-threshold validation/test predictions and then calls the shared evaluator in `final_common.py`.

```bash
python scripts/final_compare_experiments.py   --project-root /content/drive/MyDrive/vindr_mammo   --allow-missing
```

Outputs are written under:

```text
<PROJECT_ROOT>/experiments_final/comparison/
```

Generate the full result visualization package:

```bash
python scripts/generate_all_paper_visuals.py   --project-root /content/drive/MyDrive/vindr_mammo   --overwrite
```

The qualitative mammogram panels generated by this command are intended for authorized local use. They are intentionally excluded from this public repository package.

## Evaluation protocol

- Primary model-ranking metric: COCO `mAP50-95`.
- Additional metrics: `mAP50`, `AP75`, COCO area-based AP, precision, recall, F1, PR curves, FROC, latency, FPS, and peak GPU memory.
- Best checkpoint: validation mAP50-95.
- Confidence threshold: validation Macro F1 sweep over `0.01–0.99`.
- Object matching for threshold-dependent metrics: greedy, class-sensitive IoU matching at IoU `0.50`.
- Crop+CLAHE predictions: transformed back to Raw coordinates before evaluation against the common Raw COCO annotations.
- Seed: `42`.

Detailed definitions are in [`docs/EVALUATION.md`](docs/EVALUATION.md).

## Results and limitations

Detailed tables and interpretation are available in [`docs/RESULTS.md`](docs/RESULTS.md).

Main limitations:

- A selected subset was used instead of all 20,000 images.
- Only three final experiments were completed.
- Performance is weak for the COCO small bounding-box category.
- Same-box multi-label findings were reduced to a primary label using Mass priority.
- Six Suspicious Calcification annotations did not remain valid after the Crop+CLAHE annotation audit.
- No external dataset validation was performed.

## Reproducibility notes

- The dataset is copied to local Colab storage before training to reduce Google Drive I/O overhead.
- Crop and Raw split identities are explicitly compared.
- Checkpoints and thresholds are selected on validation data only.
- The repository includes final metric tables but excludes large checkpoints and restricted medical images.
- Absolute local paths were removed from the published metric CSV files.

## References

- Nguyen, H. T. et al. VinDr-Mammo: A large-scale benchmark dataset for computer-aided diagnosis in full-field digital mammography. *Scientific Data* 10, 277 (2023).
- Ren, S., He, K., Girshick, R. & Sun, J. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. *NeurIPS* (2015).
- Jocher, G. et al. Ultralytics YOLO.
- Lin, T.-Y. et al. Microsoft COCO: Common Objects in Context. *ECCV* (2014).
- Bradski, G. The OpenCV Library. *Dr. Dobb's Journal* (2000).

## License

The source code in this repository is released under the [MIT License](LICENSE). The dataset and any derived medical images remain subject to the VinDr-Mammo / PhysioNet terms and are not covered by the repository code license.
