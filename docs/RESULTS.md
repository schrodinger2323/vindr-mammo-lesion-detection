# Results

## Overall test results

| Model | mAP50-95 | mAP50 | AP75 | APsmall | APmedium | APlarge | Macro P | Macro R | Macro F1 | Micro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8s + Raw PNG | 0.0939 | 0.2028 | 0.0603 | 0.0000 | 0.0371 | 0.1161 | 0.3158 | 0.1739 | 0.2243 | 0.2824 |
| Faster R-CNN + Raw PNG | 0.1565 | 0.3276 | 0.1273 | 0.0022 | 0.0854 | 0.2109 | 0.4141 | 0.3409 | 0.3275 | 0.3725 |
| **Faster R-CNN + Crop+CLAHE** | **0.1583** | **0.3555** | **0.1327** | **0.0048** | 0.0408 | **0.2302** | 0.4093 | **0.3548** | **0.3782** | **0.3900** |

## Per-class test results

### Mass

| Model | AP50-95 | AP50 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| YOLOv8s + Raw PNG | 0.1810 | 0.3852 | 0.6316 | 0.3478 | 0.4486 |
| Faster R-CNN + Raw PNG | **0.2415** | **0.4805** | 0.3838 | **0.5507** | 0.4524 |
| Faster R-CNN + Crop+CLAHE | 0.2123 | 0.4485 | 0.4776 | 0.4638 | **0.4706** |

### Suspicious Calcification

| Model | AP50-95 | AP50 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| YOLOv8s + Raw PNG | 0.0068 | 0.0205 | 0.0000 | 0.0000 | 0.0000 |
| Faster R-CNN + Raw PNG | 0.0715 | 0.1747 | **0.4444** | 0.1311 | 0.2025 |
| **Faster R-CNN + Crop+CLAHE** | **0.1044** | **0.2625** | 0.3409 | **0.2459** | **0.2857** |

## Runtime

| Model | Mean latency | Median | P95 | End-to-end FPS | Peak GPU memory |
|---|---:|---:|---:|---:|---:|
| YOLOv8s + Raw PNG | **10.46 ms** | **10.42 ms** | **10.85 ms** | **20.54** | **373 MB** |
| Faster R-CNN + Raw PNG | 118.18 ms | 115.70 ms | 130.10 ms | 6.08 | 1,010 MB |
| Faster R-CNN + Crop+CLAHE | 102.13 ms | 98.02 ms | 123.82 ms | 8.24 | 1,057 MB |

## Interpretation

- Faster R-CNN outperformed YOLOv8s in detection accuracy on this subset.
- Crop+CLAHE produced a small mAP50-95 increase but clearer gains in mAP50, Macro F1, and Suspicious Calcification detection.
- Mass AP50 decreased slightly after preprocessing, indicating a class-dependent effect rather than a uniform improvement.
- YOLOv8s offered substantially lower latency and memory usage.
- COCO small-box AP remained very low. Because COCO size categories are based on box area and the small subset is limited, APsmall should be interpreted cautiously.

## Limitations

1. The selected subset is not the complete VinDr-Mammo dataset.
2. YOLOv8s Crop+CLAHE was not completed in the final experiment set.
3. Multi-label same-box findings were reduced to one primary label.
4. Six Suspicious Calcification boxes did not remain valid after the Crop+CLAHE audit.
5. No independent external dataset was used.
6. Results come from one fixed split and one seed rather than repeated cross-validation.
7. The results are research outputs and not a clinically validated diagnostic system.
