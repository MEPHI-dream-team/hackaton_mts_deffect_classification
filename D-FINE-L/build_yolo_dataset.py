from pathlib import Path
from collections import Counter
import random
import shutil

# Настройки

ROOT = Path(__file__).parent
IMAGES = ROOT / "CV_Dataset"
ANNOTATIONS = ROOT / "telecom_dataset"
OUTPUT = ROOT / "dataset_yolo_balanced"
RATIOS = [0.70, 0.20, 0.10]
NAMES = ["train", "val", "test"]
CLASSES = [
    "support_damage",
    "other_metal_structure_damage",
    "fastener_defect",
    "plastic_damage",
    "foreign_object",
]

SEED = 42
ITERATIONS = 100000

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if OUTPUT.exists():
    raise FileExistsError(f"Папка уже существует: {OUTPUT}")

random.seed(SEED)

# Чтение данных

images = sorted(
    p for p in IMAGES.rglob("*")
    if p.is_file() and p.suffix.lower() in EXTENSIONS
)

annotations = {p.stem: p for p in ANNOTATIONS.rglob("*.txt")}

items = []
class_names = set()

for image in images:
    label = annotations.get(image.stem)
    counts = Counter()

    if label:
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts:
                c = int(parts[0])
                counts[c] += 1
                class_names.add(c)

    items.append({
        "image": image,
        "label": label,
        "counts": counts
    })

classes = sorted(class_names)
total = len(items)

# Проверяем соответствие ID классов
if classes != list(range(len(CLASSES))):
    raise ValueError(
        f"Обнаружены ID классов: {classes}. "
        f"Ожидались: {list(range(len(CLASSES)))}"
    )

# Векторы признаков

vectors = [
    [item["counts"][c] for c in classes]
    for item in items
]

totals = [
    sum(v[c] for v in vectors)
    for c in range(len(classes))
]

# Размеры выборок

sizes = [
    round(total * RATIOS[0]),
    round(total * RATIOS[1]),
    0
]
sizes[2] = total - sizes[0] - sizes[1]

targets = [
    [totals[c] * RATIOS[s] for c in range(len(classes))]
    for s in range(3)
]

# Оценка баланса

def score(groups):
    result = 0

    for s in range(3):
        for c in range(len(classes)):
            actual = sum(vectors[i][c] for i in groups[s])
            target = targets[s][c]

            result += (
                (actual - target) / max(target, 1)
            ) ** 2

    return result

# Начальное распределение

groups = [[], [], []]
order = list(range(total))
random.shuffle(order)

order.sort(
    key=lambda i: sum(vectors[i]),
    reverse=True
)

for i in order:
    available = [
        s for s in range(3)
        if len(groups[s]) < sizes[s]
    ]

    def placement_score(s):
        value = 0

        for c in range(len(classes)):
            target = targets[s][c]
            current = sum(
                vectors[j][c] for j in groups[s]
            )

            value += (
                vectors[i][c] * (target - current)
                / max(target, 1)
            )

        return value

    selected = max(available, key=placement_score)
    groups[selected].append(i)

# Балансировка

best = score(groups)

for _ in range(ITERATIONS):
    a, b = random.sample(range(3), 2)

    if not groups[a] or not groups[b]:
        continue

    ia = random.choice(groups[a])
    ib = random.choice(groups[b])

    groups[a].remove(ia)
    groups[b].remove(ib)

    groups[a].append(ib)
    groups[b].append(ia)

    current = score(groups)

    if current < best:
        best = current
    else:
        groups[a].remove(ib)
        groups[b].remove(ia)

        groups[a].append(ia)
        groups[b].append(ib)

# Создание датасета

for s, name in enumerate(NAMES):
    image_dir = OUTPUT / "images" / name
    label_dir = OUTPUT / "labels" / name

    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    for i in groups[s]:
        item = items[i]

        shutil.copy2(
            item["image"],
            image_dir / item["image"].name
        )

        destination = label_dir / f"{item['image'].stem}.txt"

        if item["label"]:
            shutil.copy2(item["label"], destination)
        else:
            destination.write_text("", encoding="utf-8")

# DATA.YAML

yaml = [
    "path: .",
    "train: images/train",
    "val: images/val",
    "test: images/test",
    "",
    f"nc: {len(CLASSES)}",
    "names:"
]

for i, name in enumerate(CLASSES):
    yaml.append(f"  {i}: {name}")

(OUTPUT / "data.yaml").write_text(
    "\n".join(yaml) + "\n",
    encoding="utf-8"
)

# Статистика

print("\nИТОГОВОЕ РАСПРЕДЕЛЕНИЕ")
print("=" * 65)

for s, name in enumerate(NAMES):
    print(f"\n{name.upper()}: {len(groups[s])} изображений")

    for c in classes:
        photos = sum(
            c in items[i]["counts"]
            for i in groups[s]
        )

        boxes = sum(
            items[i]["counts"][c]
            for i in groups[s]
        )

        print(f"{CLASSES[c]}: {photos} фото, {boxes} рамок")

print("\nВсего изображений:", total)
print("Всего рамок:", sum(totals))
print("Оценка дисбаланса:", round(best, 5))
print("Результат:", OUTPUT)
