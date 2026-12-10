from settings import settings
import albumentations as A
import cv2
import numpy as np
from pathlib import Path
import os


def get_image_boxes(file_name):
    coord_arr = [[23,  74, 295, 388], [252, 161, 377, 294]]
    class_names = ['cat', 'dog']
    return np.array(coord_arr, dtype=np.float32), class_names

def use_augmentation(image_path):
    transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Rotate(limit=15, p=0.5),],
    bbox_params=A.BboxParams(
        format='pascal_voc',
        label_fields=['class_labels']
        )
    )

    image = cv2.imread(image_path)
    bboxes, class_labels = get_image_boxes(image_path)
    augmented = transform(image=image, bboxes=bboxes, class_labels=class_labels)
    aug_image = augmented['image']
    aug_bboxes = augmented['bboxes']
    aug_labels = augmented['class_labels']
    return aug_image, aug_bboxes, aug_labels

def augmentate_folder():
    os.makedirs(settings.labeled_data_folder, exist_ok=True)
    for p in Path(f'{settings.raw_data_folder}/images').glob("*.png"):
        base = p.stem
        aug_image, aug_bboxes, aug_labels = use_augmentation(p)
        cv2.imwrite(os.path.join(settings.labeled_data_folder, f"{base}_aug.jpg"), aug_image)