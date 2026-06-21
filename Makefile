PROJECT_ROOT ?= /content/drive/MyDrive/vindr_mammo
WORK_ROOT ?= /content/vindr_mammo_final_work
DEVICE ?= 0
YOLO_BATCH ?= 8

.PHONY: check train-yolo-raw train-fasterrcnn-raw train-best-crop compare visuals

check:
	python -m py_compile scripts/*.py

train-yolo-raw:
	python scripts/final_train_yolov8s.py --variant raw --project-root $(PROJECT_ROOT) --work-root $(WORK_ROOT) --batch $(YOLO_BATCH) --device $(DEVICE)

train-fasterrcnn-raw:
	python scripts/final_train_fasterrcnn.py --variant raw --project-root $(PROJECT_ROOT) --work-root $(WORK_ROOT) --device $(DEVICE)

train-best-crop:
	python scripts/final_run_best_crop_clahe.py --project-root $(PROJECT_ROOT) --work-root $(WORK_ROOT) --yolo-batch $(YOLO_BATCH) --device $(DEVICE)

compare:
	python scripts/final_compare_experiments.py --project-root $(PROJECT_ROOT) --allow-missing

visuals:
	python scripts/generate_all_paper_visuals.py --project-root $(PROJECT_ROOT) --overwrite
