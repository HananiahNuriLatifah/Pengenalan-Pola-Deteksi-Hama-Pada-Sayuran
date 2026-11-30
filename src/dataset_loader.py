"""
Modul Pemuatan Dataset Deteksi Hama Sayuran
Mendukung dataset utama (format YOLO) dan dataset tambahan (folder per kelas, mis. Kaggle/CCMT).
Mata Kuliah: Pengenalan Pola
"""

import os
import re
import json
import random
from collections import defaultdict
import cv2

DEFAULT_CLASSES = [
    "Ants", "Bees", "Beetles", "Caterpillars", "Earthworms",
    "Earwigs", "Grasshoppers", "Moths", "Slugs", "Snails",
    "Wasps", "Weevils"
]

CLASS_NAMES_ID = {
    "Ants": "Semut",
    "Bees": "Lebah",
    "Beetles": "Kumbang",
    "Caterpillars": "Ulat Daun",
    "Earthworms": "Cacing Tanah",
    "Earwigs": "Cocopot (Serangga Capit)",
    "Grasshoppers": "Belalang",
    "Moths": "Ngengat",
    "Slugs": "Lintah Bulan (Siput Telanjang)",
    "Snails": "Bekicot (Siput Cangkang)",
    "Wasps": "Tawon",
    "Weevils": "Kumbang Moncong",
}

# Pemetaan kata kunci folder dataset tambahan (mis. Kaggle CCMT / ScienceDirect S2352340923004250)
EXTRA_CLASS_KEYWORD_MAP = {
    "ant": "Ants",
    "bee": "Bees",
    "beetle": "Beetles",
    "leaf beetle": "Beetles",
    "caterpillar": "Caterpillars",
    "fall armyworm": "Caterpillars",
    "armyworm": "Caterpillars",
    "earthworm": "Earthworms",
    "earwig": "Earwigs",
    "grasshopper": "Grasshoppers",
    "grasshoper": "Grasshoppers",
    "moth": "Moths",
    "slug": "Slugs",
    "snail": "Snails",
    "wasp": "Wasps",
    "weevil": "Weevils",
}

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _has_split_data(dataset_dir: str, split: str) -> bool:
    """Memeriksa apakah split tertentu memiliki folder images dan labels yang terisi."""
    img_dir = os.path.join(dataset_dir, split, "images")
    lbl_dir = os.path.join(dataset_dir, split, "labels")
    return (
        os.path.isdir(img_dir)
        and os.path.isdir(lbl_dir)
        and len(os.listdir(img_dir)) > 0
        and len(os.listdir(lbl_dir)) > 0
    )


def resolve_dataset_dir(project_root: str) -> str:
    """
    Menentukan direktori dataset yang lengkap (memiliki train & valid/test berlabel).
    Prioritas: ./dataset di dalam proyek, lalu fallback ke ../dataset.
    """
    candidates = [
        os.path.join(project_root, "dataset"),
        os.path.abspath(os.path.join(project_root, "..", "dataset")),
    ]
    for cand in candidates:
        if _has_split_data(cand, "train") and (_has_split_data(cand, "valid") or _has_split_data(cand, "test")):
            return cand
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return candidates[0]


def resolve_test_images_dir(project_root: str) -> str:
    """Menentukan direktori gambar uji (test/images) dari ./dataset atau ../dataset."""
    candidates = [
        os.path.join(project_root, "dataset", "test", "images"),
        os.path.abspath(os.path.join(project_root, "..", "dataset", "test", "images")),
    ]
    for cand in candidates:
        if os.path.isdir(cand) and len(os.listdir(cand)) > 0:
            return cand
    return candidates[0]


def get_class_names(dataset_dir: str) -> list[str]:
    """Membaca daftar nama kelas dari data.yaml jika ada, atau menggunakan default."""
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    if os.path.exists(yaml_path):
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                content = f.read()
            match = re.search(r"names:\s*\[(.*?)\]", content, re.DOTALL)
            if match:
                raw_names = match.group(1)
                names = [n.strip().strip("'\"") for n in raw_names.split(",") if n.strip().strip("'\"")]
                if len(names) > 0:
                    return names
        except Exception:
            pass
    return DEFAULT_CLASSES


def get_yolo_bbox_crop(img, img_path: str, pad_ratio: float = 0.15):
    """
    Mengambil potongan ROI objek hama berdasarkan bounding box YOLO (.txt) bila tersedia.
    Mengembalikan None jika label tidak ada atau bbox sudah mencakup hampir seluruh citra.
    """
    lbl_path = img_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)
    lbl_path = os.path.splitext(lbl_path)[0] + ".txt"
    if not os.path.exists(lbl_path):
        return None
    try:
        with open(lbl_path, "r", encoding="utf-8") as f:
            parts = f.readline().strip().split()
        if len(parts) < 5:
            return None
        xc, yc, bw, bh = map(float, parts[1:5])
        h, w = img.shape[:2]
        pad_w, pad_h = bw * pad_ratio, bh * pad_ratio
        x1 = max(0, int((xc - bw / 2.0 - pad_w) * w))
        y1 = max(0, int((yc - bh / 2.0 - pad_h) * h))
        x2 = min(w, int((xc + bw / 2.0 + pad_w) * w))
        y2 = min(h, int((yc + bh / 2.0 + pad_h) * h))
        crop_w, crop_h = x2 - x1, y2 - y1
        if crop_w < 16 or crop_h < 16 or (crop_w * crop_h) > 0.85 * w * h:
            return None
        return img[y1:y2, x1:x2]
    except Exception:
        return None


def load_dataset_samples(
    dataset_dir: str,
    split: str = "train",
    max_samples_per_class: int | None = None,
    random_seed: int = 42,
    cache_dir: str | None = None
) -> tuple[list[str], list[int], list[str]]:
    """
    Memuat sampel citra dan labelnya secara seimbang antar kelas dengan opsi caching.
    Jika max_samples_per_class=None, seluruh citra pada split dimuat.
    """
    random.seed(random_seed)
    class_names = get_class_names(dataset_dir)
    images_dir = os.path.join(dataset_dir, split, "images")
    labels_dir = os.path.join(dataset_dir, split, "labels")

    if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
        raise FileNotFoundError(f"Folder split {split} tidak ditemukan di {dataset_dir}")

    if cache_dir is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cache_dir = os.path.join(project_root, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f".cache_index_{split}.json")

    class_to_images = defaultdict(list)
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as cf:
                cached_data = json.load(cf)
            for k, v in cached_data.items():
                class_to_images[int(k)] = v
        except Exception:
            class_to_images = defaultdict(list)

    if not class_to_images:
        img_by_stem = {}
        for fname in os.listdir(images_dir):
            stem, ext = os.path.splitext(fname)
            if ext.lower() in VALID_IMAGE_EXTS:
                img_by_stem[stem] = os.path.join(images_dir, fname)

        for lf in sorted(os.listdir(labels_dir)):
            if not lf.endswith(".txt"):
                continue
            stem = os.path.splitext(lf)[0]
            if stem not in img_by_stem:
                continue
            lbl_path = os.path.join(labels_dir, lf)
            try:
                with open(lbl_path, "r", encoding="utf-8") as f:
                    line = f.readline()
                first_parts = line.strip().split() if line else []
                if not first_parts:
                    continue
                class_id = int(first_parts[0])
                if 0 <= class_id < len(class_names):
                    class_to_images[class_id].append(img_by_stem[stem])
            except Exception:
                continue

        try:
            with open(cache_file, "w", encoding="utf-8") as cf:
                json.dump(class_to_images, cf)
        except Exception:
            pass

    selected_images = []
    selected_labels = []

    for cls_id in range(len(class_names)):
        imgs = class_to_images.get(cls_id, [])
        if not imgs:
            continue
        if max_samples_per_class is not None and len(imgs) > max_samples_per_class:
            imgs = random.sample(imgs, max_samples_per_class)
        for img_p in imgs:
            selected_images.append(img_p)
            selected_labels.append(cls_id)

    return selected_images, selected_labels, class_names


def load_additional_dataset_samples(
    extra_dir: str,
    class_names: list[str],
    max_samples_per_class: int | None = 500,
    random_seed: int = 42,
) -> tuple[list[str], list[int], dict[str, int]]:
    """
    Memuat dataset tambahan berbasis struktur folder-per-kelas (seperti Kaggle CCMT / Mendeley)
    dan memetakannya ke kelas hama yang bersesuaian.
    """
    if not os.path.isdir(extra_dir):
        return [], [], {}

    class_to_idx = {name: i for i, name in enumerate(class_names)}
    grouped = defaultdict(list)

    for root, _, files in os.walk(extra_dir):
        folder_norm = os.path.basename(root).lower().replace("_", " ").replace("-", " ").strip()
        matched_class = None
        for kw, target in EXTRA_CLASS_KEYWORD_MAP.items():
            if kw in folder_norm and target in class_to_idx:
                matched_class = target
                break
        if matched_class is None:
            continue

        for fname in files:
            if os.path.splitext(fname)[1].lower() in VALID_IMAGE_EXTS:
                grouped[matched_class].append(os.path.join(root, fname))

    rng = random.Random(random_seed)
    extra_imgs, extra_lbls = [], []
    summary = {}
    for cls_name, paths in sorted(grouped.items()):
        if max_samples_per_class is not None and len(paths) > max_samples_per_class:
            paths = rng.sample(paths, max_samples_per_class)
        cls_idx = class_to_idx[cls_name]
        extra_imgs.extend(paths)
        extra_lbls.extend([cls_idx] * len(paths))
        summary[cls_name] = len(paths)

    return extra_imgs, extra_lbls, summary
