"""
Modul Pemuatan Dataset Deteksi Hama Sayuran
Mata Kuliah: Pengenalan Pola
"""

import os
import glob
import re
import json
import random
from collections import defaultdict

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

def load_dataset_samples(
    dataset_dir: str,
    split: str = "train",
    max_samples_per_class: int = 40,
    random_seed: int = 42,
    cache_dir: str = None
) -> tuple[list[str], list[int], list[str]]:
    """
    Memuat sampel citra dan labelnya secara seimbang antar kelas dengan opsi caching.
    """
    random.seed(random_seed)
    class_names = get_class_names(dataset_dir)
    images_dir = os.path.join(dataset_dir, split, "images")
    labels_dir = os.path.join(dataset_dir, split, "labels")

    if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
        raise FileNotFoundError(f"Folder split {split} tidak ditemukan di {dataset_dir}")

    # Cek cache index jika ada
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
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        img_by_stem = {}
        for fname in os.listdir(images_dir):
            stem, ext = os.path.splitext(fname)
            if ext.lower() in valid_exts:
                img_by_stem[stem] = os.path.join(images_dir, fname)

        label_files = sorted(os.listdir(labels_dir))
        for lf in label_files:
            if not lf.endswith(".txt"):
                continue
            stem = os.path.splitext(lf)[0]
            if stem not in img_by_stem:
                continue
            
            lbl_path = os.path.join(labels_dir, lf)
            try:
                with open(lbl_path, "r", encoding="utf-8") as f:
                    line = f.readline()
                if not line:
                    continue
                first_parts = line.strip().split()
                if not first_parts:
                    continue
                class_id = int(first_parts[0])
                if 0 <= class_id < len(class_names):
                    class_to_images[class_id].append(img_by_stem[stem])
            except Exception:
                continue

        # Simpan ke cache agar pemanggilan berikutnya instan (< 0.1 detik)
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
