import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
import json
import shutil
import inspect
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
)

# Настройки проекта

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "CV_Dataset"
INPUT_JSON = (
    ROOT / "results" / "qwen3_5_9b_v2" / "results_dino.json"
)
OUTPUT = ROOT / "results" / "grounding_dino"
VIS_DIR = OUTPUT / "visualized"

# Экспорт для CVAT
CVAT_OUTPUT = ROOT / "cvat_import"
CVAT_IMAGES = CVAT_OUTPUT / "images"

CLASSES = [
    "support_damage",
    "other_metal_structure_damage",
    "fastener_defect",
    "plastic_damage",
    "foreign_object",
]

OUTPUT.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "IDEA-Research/grounding-dino-base"

BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.20

DEVICE = "cuda"

# Фильтрация рамок

def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)

    intersection = iw * ih

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


def remove_overlapping_boxes(detections):
    detections = sorted(
        detections,
        key=lambda x: x["confidence"],
        reverse=True,
    )

    kept = []

    for candidate in detections:
        overlaps = False

        for existing in kept:
            if box_iou(candidate["bbox"], existing["bbox"]) > 0:
                overlaps = True
                break

        if not overlaps:
            kept.append(candidate)

    return kept


# Экспорт в CVAT (COCO)

def export_to_cvat(records):

    CVAT_OUTPUT.mkdir(parents=True, exist_ok=True)
    CVAT_IMAGES.mkdir(parents=True, exist_ok=True)

    categories = [
        {
            "id": i + 1,
            "name": name,
            "supercategory": "defect",
        }
        for i, name in enumerate(CLASSES)
    ]

    images = []
    annotations = []

    image_id = 1
    annotation_id = 1
    missing = 0

    for record in records:

        image_name = record["image_name"]
        source_image = DATASET / image_name

        if not source_image.exists():
            print(f"Нет изображения для CVAT: {image_name}")
            missing += 1
            continue

        # Размеры берём из результатов DINO,
        # а если их нет — из исходного изображения.
        width = record.get("image_width")
        height = record.get("image_height")

        if not width or not height:
            with Image.open(source_image) as img:
                width, height = img.size

        shutil.copy2(
            source_image,
            CVAT_IMAGES / image_name,
        )

        images.append({
            "id": image_id,
            "file_name": image_name,
            "width": width,
            "height": height,
        })

        for detection in record.get("detections", []):

            class_name = detection.get("class")

            if class_name not in CLASSES:
                continue

            x1, y1, x2, y2 = detection["bbox"]

            # XYXY -> COCO XYWH
            x = max(0, float(x1))
            y = max(0, float(y1))
            x2 = min(width, float(x2))
            y2 = min(height, float(y2))

            box_width = x2 - x
            box_height = y2 - y

            if box_width <= 0 or box_height <= 0:
                continue

            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": CLASSES.index(class_name) + 1,
                "bbox": [
                    x,
                    y,
                    box_width,
                    box_height,
                ],
                "area": box_width * box_height,
                "iscrowd": 0,
                "attributes": {
                    "confidence": detection.get("confidence"),
                },
            })

            annotation_id += 1

        image_id += 1

    coco = {
        "info": {
            "description": "Grounding DINO predictions",
            "version": "1.0",
        },
        "licenses": [],
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }

    with open(
        CVAT_OUTPUT / "annotations.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)

    print("\n========== ЭКСПОРТ В CVAT ==========")
    print(f"Изображений: {len(images)}")
    print(f"Рамок: {len(annotations)}")
    print(f"Отсутствующих изображений: {missing}")
    print(f"Результат: {CVAT_OUTPUT}")


# Загрузка данных

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    records = json.load(f)

if not isinstance(records, list):
    raise ValueError("Ожидался корневой JSON-список")

print(f"Изображений: {len(records)}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA недоступна")

print(f"GPU: {torch.cuda.get_device_name(0)}")

# Загрузка модели

print("\nЗагрузка Grounding DINO...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForZeroShotObjectDetection.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
).to(DEVICE)

model.eval()

print("Модель загружена")


parameters = inspect.signature(
    processor.post_process_grounded_object_detection
).parameters

threshold_arg = (
    "box_threshold"
    if "box_threshold" in parameters
    else "threshold"
)

print(f"Параметр порога: {threshold_arg}")


# Запуск модели

results = []

for i, item in enumerate(records, 1):

    name = item["image_name"]
    class_name = item["class"]
    prompt = item.get("dino_prompt")

    print(f"\n[{i}/{len(records)}] {name}")

    image_path = DATASET / name

    if not image_path.exists():
        print("Изображение не найдено")

        results.append({
            "image_name": name,
            "class": class_name,
            "status": "image_not_found",
            "detections": [],
        })
        continue

    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    detections = []

    if class_name != "no_defect":

        if not isinstance(prompt, str) or not prompt.strip():
            print("Пустой prompt")

            results.append({
                "image_name": name,
                "class": class_name,
                "status": "invalid_prompt",
                "dino_prompt": prompt,
                "image_width": width,
                "image_height": height,
                "detections": [],
            })

            continue

        prompt = prompt.strip()

        if not prompt.endswith("."):
            prompt += "."

        inputs = processor(
            images=image,
            text=prompt,
            return_tensors="pt",
        ).to(DEVICE)

        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.float16):
                outputs = model(**inputs)

        kwargs = {
            "text_threshold": TEXT_THRESHOLD,
            "target_sizes": [(height, width)],
            threshold_arg: BOX_THRESHOLD,
        }

        output = processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            **kwargs,
        )[0]

        boxes = output["boxes"].float().cpu().tolist()
        scores = output["scores"].float().cpu().tolist()

        for box, score in zip(boxes, scores):

            x1, y1, x2, y2 = map(float, box)

            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "bbox": [
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2),
                ],
                "confidence": round(float(score), 5),
                "class": class_name,
            })

        detections = remove_overlapping_boxes(detections)

    # Визуализация

    visual = image.copy()
    draw = ImageDraw.Draw(visual)

    for det in detections:

        x1, y1, x2, y2 = det["bbox"]

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=4,
        )

        draw.text(
            (x1, max(0, y1 - 20)),
            f"{class_name} {det['confidence']:.2f}",
            fill="red",
        )

    visual.save(
        VIS_DIR / f"{Path(name).stem}.jpg",
        quality=95,
    )

    results.append({
        "image_name": name,
        "class": class_name,
        "dino_prompt": prompt,
        "image_width": width,
        "image_height": height,
        "detections": detections,
    })

    print(f"Рамок после фильтрации: {len(detections)}")

    # Сохранение после каждого изображения
    temp = OUTPUT / "predictions.tmp"

    with open(temp, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    temp.replace(OUTPUT / "predictions.json")


# Результаты

print("\nГОТОВО")
print(f"Обработано: {len(results)}")
print(f"JSON: {OUTPUT / 'predictions.json'}")
print(f"Изображения: {VIS_DIR}")

# Автоматическая конвертация результатов в COCO для CVAT
export_to_cvat(results)
