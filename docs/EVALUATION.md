# Evaluation Protocol

## Common evaluator

YOLOv8s and Faster R-CNN retain their own model-specific training and inference behavior. Their exported detections are converted to the COCO result format and evaluated through the same `pycocotools.COCOeval` code path.

## Ranking metrics

- mAP50-95: primary experiment-ranking metric
- mAP50
- AP75
- APsmall, APmedium, APlarge using COCO bounding-box area ranges

COCO area categories are based on annotation box area in pixels, not clinical lesion diameter:

- small: area < 32² pixels
- medium: 32² ≤ area < 96² pixels
- large: area ≥ 96² pixels

## Threshold-dependent metrics

- precision
- recall
- F1-score
- raw and normalized spatial confusion matrix
- precision-recall curves
- FROC curves

## Confidence-threshold selection

Validation predictions are evaluated at confidence thresholds from 0.01 to 0.99. The threshold with the highest validation Macro F1 is selected. Recall and precision are used as tie-breakers. The selected threshold is then fixed for the test set.

Final selected thresholds:

| Experiment | Confidence threshold |
|---|---:|
| YOLOv8s + Raw PNG | 0.27 |
| Faster R-CNN + Raw PNG | 0.55 |
| Faster R-CNN + Crop+CLAHE | 0.74 |

## Matching rule

Threshold-dependent counts use greedy class-sensitive matching at IoU ≥ 0.50.

- Correct class and IoU ≥ 0.50: true positive
- Unmatched prediction: false positive
- Unmatched ground-truth object: false negative

The spatial confusion matrix also represents class substitutions and background errors.

## Crop+CLAHE coordinate normalization

Crop models predict in cropped-image coordinates. Before common validation/test evaluation:

1. crop identity is matched to the original Raw image,
2. crop offsets are read from the transformation log,
3. predictions are translated to Raw pixel coordinates,
4. boxes are clipped to Raw dimensions,
5. Raw COCO image IDs are assigned.

This makes the Raw and Crop+CLAHE experiment scores comparable against the same ground truth.

## Runtime evaluation

Reported runtime values include:

- model-only mean, median, and p95 latency,
- end-to-end throughput,
- peak allocated GPU memory.

Model latency uses warm-up iterations and a fixed sample of test images. End-to-end FPS also includes the surrounding data and prediction pipeline, so it should not be confused with model-only reciprocal latency.
