# Final VinDr-Mammo Colab Experiments

Bu akista hazir VinDr-Mammo iki sinifli veri seti ve mevcut
train/validation/test splitleri aynen kullanilir. Veri secimi, DICOM donusumu
ve split uretimi yeniden yapilmaz.

Tum ciktilar su kok altina yazilir:

```text
/content/drive/MyDrive/vindr_mammo/experiments_final/[model_name]/
```

Farkli Drive yolu kullaniyorsan komutlara `--project-root` ekle.

## 1. Colab hazirligi

```python
from google.colab import drive
drive.mount("/content/drive")
%cd /content/drive/MyDrive/vindr_mammo
```

Gerekirse:

```bash
!pip install -q -r requirements.txt
```

## 2. Raw PNG deneyleri

YOLOv8s + Raw PNG:

```bash
!python scripts/final_train_yolov8s.py --variant raw --batch 16
```

Faster R-CNN ResNet50-FPN + Raw PNG:

```bash
!python scripts/final_train_fasterrcnn.py --variant raw
```

Bu iki komut bittikten sonra raw modellerin validation `mAP50-95` sonuclari
`experiments_final/*/metrics/summary.json` icine yazilmis olur.

## 3. En iyi raw model + Crop+CLAHE

Asagidaki komut test setine bakmadan, sadece raw validation `mAP50-95`
sonuclarini karsilastirir ve Crop+CLAHE deneyini kazanan modelle calistirir:

```bash
!python scripts/final_run_best_crop_clahe.py
```

Eger dorduncu panel/ablasyon icin diger modelin Crop+CLAHE kosusunu da
uretmek istersen manuel calistirabilirsin:

```bash
!python scripts/final_train_yolov8s.py --variant crop_clahe --batch 16
!python scripts/final_train_fasterrcnn.py --variant crop_clahe
```

`final_compare_experiments.py` var olan gercek ciktilari toplar; uc deney varsa
ucunu, iki Crop+CLAHE kosusu da varsa dort modeli karsilastirir.

## 4. Karsilastirma ve nitel panel

Tum egitimler bittikten sonra:

```bash
!python scripts/final_compare_experiments.py
```

Uretilen ortak dosyalar:

```text
experiments_final/comparison/
  all_models_test_metrics.csv
  comparison_mAP50_mAP50-95.png
  qualitative_gt_and_model_predictions.png
  README_RESULT_SUMMARY.md
```

## 5. Model ayarlari

YOLOv8s:

- `imgsz=640`
- maksimum `100 epoch`
- `patience=20`
- `yolov8s.pt` COCO pretrained baslangic
- Ultralytics letterbox/loss/inference/NMS akisi korunur
- train-only hafif augmentation: horizontal flip, kucuk rotation,
  sinirli scale/translation
- mosaic, mixup, copy-paste ve vertical flip kapali

Faster R-CNN ResNet50-FPN:

- `min_size=800`, `max_size=1333`
- goruntu en-boy orani model transform tarafindan korunur
- maksimum `50 epoch`
- `patience=10`
- batch size `2`
- SGD: `lr=0.005`, `momentum=0.9`, `weight_decay=0.0005`
- COCO pretrained ResNet50-FPN
- train-only horizontal flip; bbox ayni kararla donusturulur

## 6. Ortak degerlendirme

Her model kendi dogal inference ve NMS islemini kullandiktan sonra validation
ve test tahminleri COCO JSON formatina aktarilir.

Ortak olarak hesaplananlar:

- genel ve sinif bazli `mAP50-95`
- `mAP50`, `AP75`
- `AP small / medium / large`
- validation setinde secilip testte sabitlenen confidence threshold ile
  Precision, Recall ve F1
- PR egrileri
- FROC egrileri
- ham ve normalize confusion matrix
- inference suresi, FPS ve GPU bellek kullanimi

Ana model siralamasi yalnizca ortak `pycocotools COCOeval` sonuclarina gore
yapilir. Test seti model, epoch, threshold veya hiperparametre secimi icin
kullanilmaz.

## 7. Her deney klasoru

Her model icin beklenen yapi:

```text
experiments_final/[model_name]/
  train/weights/best.pt
  train/weights/last.pt
  logs/train_log.csv
  predictions/val_predictions.json
  predictions/test_predictions.json
  metrics/checkpoint_selection.json
  metrics/validation_threshold_sweep.csv
  metrics/val_coco_metrics.json
  metrics/test_coco_metrics.json
  metrics/test_metrics.csv
  metrics/summary.json
  figures/training_loss_val_map_curves.png
  figures/precision_recall_curves.png
  figures/froc_curves.png
  figures/confusion_matrix_raw.png
  figures/confusion_matrix_normalized.png
```
