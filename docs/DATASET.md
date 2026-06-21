# Dataset and Subset Construction

## Original dataset

VinDr-Mammo contains 5,000 mammography studies and 20,000 full-field digital mammography images. Each study normally contains four standard views: right CC, right MLO, left CC, and left MLO. Suspicious findings are provided with bounding-box annotations together with breast-level assessment information.

The source images are governed by the official PhysioNet access conditions and are not included in this repository.

## Target classes

This project focuses on:

- Mass
- Suspicious Calcification

The focused task was chosen to enable a controlled detector comparison while retaining two clinically important findings with different visual characteristics.

## Study pools

The subset-selection notebook identifies three pools:

- 692 target-positive studies
- 232 hard-negative studies
- 4,076 normal-negative studies

Selected studies:

| Study group | Selected |
|---|---:|
| Target positive | 340 |
| Hard negative | 85 |
| Normal negative | 85 |
| **Total** | **510** |

Target-positive composition:

| Positive study type | Studies |
|---|---:|
| Mass and Suspicious Calcification | 102 |
| Suspicious Calcification only | 108 |
| Mass only | 130 |
| **Total** | **340** |

Hard negatives contain non-target findings but neither of the two target classes. They were retained to make the false-positive problem more realistic than a positive-versus-normal-only design.

## Study-level splitting

Splitting is performed at the study level, not at the image level. All views belonging to one examination remain in one split.

| Split | Studies | Images |
|---|---:|---:|
| Train | 356 | 1,424 |
| Validation | 77 | 308 |
| Test | 77 | 308 |
| **Total** | **510** | **2,040** |

The random seed is 42. Stratification accounts for Mass-only, Calcification-only, both-target, hard-negative, and normal-negative study groups.

## Annotation processing

The initial target extraction yielded 1,013 exploded annotation rows. Identical spatial boxes were merged, resulting in 927 unique primary boxes. Eighty-six boxes were associated with both target labels.

For a standard two-class object detection target, each box is assigned one primary class. The deterministic priority is:

1. Mass
2. Suspicious Calcification

This rule is a methodological limitation and is reported explicitly. Negative images are retained with empty YOLO label files.

## Final Raw distribution

| Split | Images | Positive | Negative | Boxes | Mass | Suspicious Calcification |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,424 | 487 | 937 | 665 | 347 | 318 |
| Validation | 308 | 104 | 204 | 132 | 78 | 54 |
| Test | 308 | 95 | 213 | 130 | 69 | 61 |
| **Total** | **2,040** | **686** | **1,354** | **927** | **494** | **433** |

## Output annotation formats

- YOLO labels for Ultralytics training
- COCO JSON annotations for common model-independent evaluation

Expected structure:

```text
prepared_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── annotations/
│   ├── instances_train.json
│   ├── instances_val.json
│   └── instances_test.json
└── logs/
```
