import os
import sys
import numpy as np
import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def test_visualizer():
    from src.visualizer import (
        plot_feature_extraction_sample,
        plot_pca_feature_space,
        plot_confusion_matrices,
        plot_model_comparison,
        plot_sample_predictions
    )

    out_dir = os.path.join(os.path.dirname(__file__), "test_output_figures")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Dummy sample image
    dummy_img_path = os.path.join(out_dir, "dummy_sample.jpg")
    dummy_img = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.circle(dummy_img, (64, 64), 30, (50, 180, 50), -1)
    cv2.imwrite(dummy_img_path, dummy_img)

    p1 = os.path.join(out_dir, "test_feature_sample.png")
    plot_feature_extraction_sample(dummy_img_path, p1)
    assert os.path.exists(p1) and os.path.getsize(p1) > 1000

    # 2. PCA plot
    np.random.seed(42)
    coords = np.random.randn(60, 2)
    labels = np.random.randint(0, 4, 60)
    classes = ["Ants", "Bees", "Beetles", "Moths"]
    p2 = os.path.join(out_dir, "test_pca.png")
    plot_pca_feature_space(coords, labels, classes, p2)
    assert os.path.exists(p2) and os.path.getsize(p2) > 1000

    # 3. Confusion matrix
    cm_svm = np.eye(4, dtype=int) * 10
    cm_rf = np.eye(4, dtype=int) * 12
    p3 = os.path.join(out_dir, "test_cm.png")
    plot_confusion_matrices(cm_svm, cm_rf, classes, p3)
    assert os.path.exists(p3) and os.path.getsize(p3) > 1000

    # 4. Model comparison bar chart
    metrics = {
        "SVM": {"accuracy": 0.82, "precision": 0.81, "recall": 0.82, "f1": 0.81},
        "RandomForest": {"accuracy": 0.88, "precision": 0.87, "recall": 0.88, "f1": 0.87}
    }
    p4 = os.path.join(out_dir, "test_metrics.png")
    plot_model_comparison(metrics, p4)
    assert os.path.exists(p4) and os.path.getsize(p4) > 1000

    # 5. Sample predictions grid
    test_imgs = [dummy_img_path] * 4
    true_lbls = [0, 1, 2, 3]
    pred_lbls = [0, 1, 0, 3] # 1 wrong
    p5 = os.path.join(out_dir, "test_preds.png")
    plot_sample_predictions(test_imgs, true_lbls, pred_lbls, classes, p5)
    assert os.path.exists(p5) and os.path.getsize(p5) > 1000

    print("[TEST PASS] All visualizer functions tested and saved figures successfully!")

if __name__ == '__main__':
    test_visualizer()
