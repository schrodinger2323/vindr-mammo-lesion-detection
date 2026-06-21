# raw_png_2class EDA Report

## Dataset

Prepared directory:

`<PROJECT_ROOT>/dataset/prepared_datasets/target2class_subset_v2_medium_balanced_raw_png_2class`

## Split Summary

| dataset        | split   |   image_count |   positive_images |   negative_images |   positive_image_rate |   empty_label_files |   box_count |   Mass_boxes |   Suspicious_Calcification_boxes |
|:---------------|:--------|--------------:|------------------:|------------------:|----------------------:|--------------------:|------------:|-------------:|---------------------------------:|
| raw_png_2class | train   |          1424 |               487 |               937 |              0.341994 |                 937 |         665 |          347 |                              318 |
| raw_png_2class | val     |           308 |               104 |               204 |              0.337662 |                 204 |         132 |           78 |                               54 |
| raw_png_2class | test    |           308 |                95 |               213 |              0.308442 |                 213 |         130 |           69 |                               61 |

## BBox Class Summary

| class_name               |   count |   mean_width_norm |   mean_height_norm |   mean_area_norm |   median_area_norm |   mean_area_px |   median_area_px |
|:-------------------------|--------:|------------------:|-------------------:|-----------------:|-------------------:|---------------:|-----------------:|
| Mass                     |     494 |         0.105     |          0.0845685 |        0.0110904 |         0.00706707 |        35798.1 |         23212.2  |
| Suspicious Calcification |     433 |         0.0972086 |          0.0842661 |        0.0154904 |         0.00308419 |        49319.9 |          9660.06 |

## Notes

- Classes:
  - 0: Mass
  - 1: Suspicious Calcification
- Same-box Mass + Suspicious Calcification annotations are converted to primary label using Mass priority.
- Empty label files are kept for negative images.
- COCO annotations are available under `annotations/`.
- YOLO labels are available under `labels/`.
