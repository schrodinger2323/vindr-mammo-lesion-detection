# crop_clahe_2class EDA Report

## Dataset

Prepared directory:

`<PROJECT_ROOT>/dataset/prepared_datasets/target2class_subset_v2_medium_balanced_crop_clahe_2class`

## Split Summary

| dataset           | split   |   image_count |   positive_images |   negative_images |   positive_image_rate |   empty_label_files |   box_count |   Mass_boxes |   Suspicious_Calcification_boxes |
|:------------------|:--------|--------------:|------------------:|------------------:|----------------------:|--------------------:|------------:|-------------:|---------------------------------:|
| crop_clahe_2class | train   |          1424 |               485 |               939 |              0.34059  |                 939 |         662 |          347 |                              315 |
| crop_clahe_2class | val     |           308 |               104 |               204 |              0.337662 |                 204 |         132 |           78 |                               54 |
| crop_clahe_2class | test    |           308 |                93 |               215 |              0.301948 |                 215 |         127 |           69 |                               58 |

## BBox Class Summary

| class_name               |   count |   mean_width_norm |   mean_height_norm |   mean_area_norm |   median_area_norm |   mean_area_px |   median_area_px |
|:-------------------------|--------:|------------------:|-------------------:|-----------------:|-------------------:|---------------:|-----------------:|
| Mass                     |     494 |          0.277438 |           0.107819 |        0.0372894 |         0.0241672  |        35798.1 |          23212.2 |
| Suspicious Calcification |     427 |          0.255094 |           0.10826  |        0.0502326 |         0.00970987 |        48240.5 |           9335.4 |

## Notes

- Classes:
  - 0: Mass
  - 1: Suspicious Calcification
- Same-box Mass + Suspicious Calcification annotations are converted to primary label using Mass priority.
- Empty label files are kept for negative images.
- COCO annotations are available under `annotations/`.
- YOLO labels are available under `labels/`.
