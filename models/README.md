# YOLO11s — Corrected Augmented (v3)

`best.pt` — 19 180 186 bytes; SHA-256: `21256b982846659aad21d1e8219a1390a290f95596686e5e486ee69a6b97008d`.

425 train images (100 manually reviewed, 325 pseudo-labeled), 40 epochs, 640 px, batch 8. Manual test: 20 images, 62 objects; mAP50 0.21008, mAP50-95 0.08791, macro F1 across six classes 0.14330, mean IoU of matched TP 0.74050. At confidence 0.25 and matching IoU 0.5: 12 TP, 50 FP, 50 FN. Exploratory prototype; manual test repeatedly inspected, not independent final validation.

From repository root: `python -m pip install -r inference/requirements.txt` then `python inference/predict.py --source path/to/photo.jpg`. CPU by default; `--device 0` for CUDA. Use trusted checkpoint files only.
