# Image Preprocessing

## Raw PNG pipeline

The Raw PNG variant is not an untouched DICOM file. It is a standardized display-ready conversion without breast cropping or CLAHE.

1. Read DICOM pixel data with `pydicom`.
2. Apply VOI LUT when available.
3. Invert MONOCHROME1 images.
4. Clip intensities to the 0.5th and 99.5th percentiles.
5. Normalize to 0–255.
6. Store as 8-bit PNG.

The mammographic anatomy and black background are otherwise preserved.

## Crop+CLAHE pipeline

### Breast-region crop

The breast foreground is estimated using:

1. Gaussian smoothing,
2. Otsu thresholding,
3. morphological opening and closing,
4. largest-contour selection,
5. a 3.5% image-boundary safety margin.

### Contrast enhancement

CLAHE is applied with:

- clip limit: 2.0
- tile grid: 8 × 8

### Bounding-box transformation

Every annotation is transformed to the cropped coordinate system. Boxes are clipped to the new image boundaries, invalid boxes are rejected, and every transformation is written to `crop_clahe_transform_log.csv`.

Before training, Raw and Crop+CLAHE image identities are compared for every split. During evaluation, Crop+CLAHE prediction boxes are mapped back to Raw image coordinates so all models are scored against the same Raw COCO ground truth.

## Audit outcome

The Raw data contain 494 Mass and 433 Suspicious Calcification primary boxes. The final Crop+CLAHE data retain 494 Mass and 427 Suspicious Calcification boxes. The six-box difference is reported rather than hidden and should be considered when interpreting preprocessing effects.
