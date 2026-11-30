import os
import sys
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def test_model_trainer():
    from src.model_trainer import compute_pca_2d, train_and_evaluate_models

    np.random.seed(42)
    n_samples_train = 120
    n_samples_test = 36
    n_features = 2051
    n_classes = 12

    X_train = np.random.randn(n_samples_train, n_features)
    y_train = np.repeat(np.arange(n_classes), n_samples_train // n_classes)

    X_test = np.random.randn(n_samples_test, n_features)
    y_test = np.repeat(np.arange(n_classes), n_samples_test // n_classes)

    class_names = [f"Class_{i}" for i in range(n_classes)]

    # Test PCA
    pca_coords, pca_model = compute_pca_2d(X_train)
    assert pca_coords.shape == (n_samples_train, 2), f"Expected shape (120, 2), got {pca_coords.shape}"
    assert pca_model.n_components_ == 2

    # Test Train and Evaluate
    results = train_and_evaluate_models(X_train, y_train, X_test, y_test, class_names)
    assert "SVM" in results, "SVM not in results"
    assert "RandomForest" in results, "RandomForest not in results"
    assert "Ensemble" in results, "Ensemble not in results"

    for model_name in ["SVM", "RandomForest", "Ensemble"]:
        res = results[model_name]
        assert "accuracy" in res
        assert "precision" in res
        assert "recall" in res
        assert "f1" in res
        assert "confusion_matrix" in res
        assert res["confusion_matrix"].shape == (n_classes, n_classes)
        assert 0.0 <= res["accuracy"] <= 1.0

    print("[TEST PASS] Model training, PCA, and evaluation test passed successfully!")

if __name__ == '__main__':
    test_model_trainer()
