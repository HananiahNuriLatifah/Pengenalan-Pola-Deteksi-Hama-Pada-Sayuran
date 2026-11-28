import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def test_dataset_loader():
    from src.dataset_loader import load_dataset_samples, get_class_names, resolve_dataset_dir

    dataset_dir = resolve_dataset_dir(PROJECT_ROOT)
    assert os.path.exists(dataset_dir), f"Dataset directory not found: {dataset_dir}"

    class_names = get_class_names(dataset_dir)
    assert len(class_names) == 12, f"Expected 12 classes, got {len(class_names)}: {class_names}"
    assert "Ants" in class_names
    assert "Bees" in class_names

    # Test loading samples with small limit for speed
    image_paths, labels, loaded_classes = load_dataset_samples(
        dataset_dir=dataset_dir,
        split='train',
        max_samples_per_class=5
    )

    assert len(image_paths) > 0, "No images loaded"
    assert len(image_paths) == len(labels), "Mismatched image paths and labels count"
    assert loaded_classes == class_names, "Loaded class names mismatch"
    assert all(os.path.exists(p) for p in image_paths), "Some loaded image paths do not exist"
    print(f"[TEST PASS] Loaded {len(image_paths)} samples across {len(set(labels))} unique classes.")

if __name__ == '__main__':
    test_dataset_loader()
