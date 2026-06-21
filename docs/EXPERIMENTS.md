# Experiments and Training Configuration

## Experiment design

| ID | Detector | Input | Purpose |
|---|---|---|---|
| E1 | YOLOv8s | Raw PNG | One-stage baseline |
| E2 | Faster R-CNN ResNet50-FPN | Raw PNG | Two-stage baseline |
| E3 | Faster R-CNN ResNet50-FPN | Crop+CLAHE | Preprocessing experiment using the best Raw architecture |

E3 was chosen from E1 and E2 using validation mAP50-95 only. Test results were not used in this decision.

## Shared principles

- COCO-pretrained weights
- random seed 42
- horizontal flip
- ±5° rotation
- up to ±5% translation
- 0.90–1.10 scaling
- best checkpoint selected by validation mAP50-95
- common COCO evaluation after prediction export

## YOLOv8s

- framework: Ultralytics
- input size: 640 × 640 with the native letterbox pipeline
- maximum epochs: 100
- patience: 20
- final batch size: 8
- mosaic, MixUp, and Copy-Paste disabled
- native Ultralytics loss, inference, and NMS retained
- exported prediction confidence floor: 0.001
- inference IoU threshold: 0.7
- maximum detections per image: 300

## Faster R-CNN

- framework: Torchvision
- architecture: Faster R-CNN ResNet50-FPN
- input transform: aspect-ratio preserving, minimum size 800 and maximum size 1333
- maximum epochs: 50
- patience: 10
- batch size: 2
- optimizer: SGD
- learning rate: 0.005
- momentum: 0.9
- weight decay: 0.0005
- StepLR: step size 15, gamma 0.1
- score threshold lowered to 0.001 for prediction export
- maximum detections per image: 300
- native RPN, ROI heads, and NMS retained

## Output layout

```text
experiments_final/<experiment_name>/
├── train/
│   └── weights/
├── logs/
├── predictions/
├── metrics/
└── figures/
```
