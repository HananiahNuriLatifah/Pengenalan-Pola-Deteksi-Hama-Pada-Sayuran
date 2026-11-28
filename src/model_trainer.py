"""
Modul Pemodelan Machine Learning, Reduksi Dimensi (PCA), dan Evaluasi
Sesuai Panduan Mata Kuliah Pengenalan Pola
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def compute_pca_2d(X_scaled: np.ndarray, random_state: int = 42) -> tuple[np.ndarray, PCA]:
    """
    Mereduksi dimensi fitur menjadi 2 komponen utama (PC1 dan PC2)
    untuk visualisasi sebaran data pola (sesuai Slide 2 Kotak 4).
    """
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    return coords, pca

def train_and_evaluate_models(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str]
) -> dict:
    """
    Melatih dua arsitektur pengklasifikasi pola:
    1. Support Vector Machine (Kernel RBF - Pemisah Margin Maksimum)
    2. Random Forest (Model Ensemble Non-linear Berbasis Tree)
    
    Mengembalikan dictionary hasil evaluasi lengkap.
    """
    models = {
        "SVM": SVC(kernel="rbf", C=2.0, gamma="scale", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
    }

    results = {}
    for name, model in models.items():
        # Latih model
        model.fit(X_train_scaled, y_train)

        # Prediksi pada himpunan data uji
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled) if hasattr(model, "predict_proba") else None

        # Evaluasi metrik
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
        report = classification_report(
            y_test, y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )

        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm,
            "classification_report": report
        }

    return results
