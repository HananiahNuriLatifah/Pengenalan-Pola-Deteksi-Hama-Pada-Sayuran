"""
Modul Pemodelan Machine Learning, Hybrid Scaling, Reduksi Dimensi (PCA), dan Evaluasi
Mendukung SVM (Kernel RBF), Random Forest, dan Ensemble (SVM + LogisticRegression + ExtraTrees).
Sesuai Panduan Mata Kuliah Pengenalan Pola.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def _softmax(scores: np.ndarray) -> np.ndarray:
    """Mengonversi skor keputusan menjadi distribusi probabilitas secara cepat."""
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


class HybridFeatureScaler:
    """
    Scaler khusus fitur hybrid:
    - Blok fitur klasik (Warna, Tekstur, Bentuk): StandardScaler -> L2 Normalizer * classical_weight
    - Blok fitur deep EfficientNet-B0: L2 Normalizer * 1.0

    Parameter `classical_weight` (default 0.25) mengatur bobot kontribusi fitur klasik
    relatif terhadap fitur deep. Bobot ini dipilih untuk menyeimbangkan dua blok fitur
    sehingga dimensi yang jauh lebih besar (1.280 deep features) tidak mendominasi total
    representasi secara tidak seimbang.
    """

    def __init__(self, classical_dim: int = 771, classical_weight: float = 0.25):
        self.classical_dim = classical_dim
        self.classical_weight = classical_weight
        self.cls_scaler = StandardScaler()
        self.cls_norm = Normalizer(norm="l2")
        self.deep_norm = Normalizer(norm="l2")

    def fit(self, X: np.ndarray, y=None):
        if X.shape[1] > self.classical_dim:
            self.cls_scaler.fit(X[:, :self.classical_dim])
        else:
            self.cls_scaler.fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if X.shape[1] > self.classical_dim:
            x_cls = self.cls_norm.transform(self.cls_scaler.transform(X[:, :self.classical_dim]))
            x_deep = self.deep_norm.transform(X[:, self.classical_dim:])
            return np.hstack([x_cls * self.classical_weight, x_deep]).astype(np.float32)
        return self.cls_norm.transform(self.cls_scaler.transform(X)).astype(np.float32)

    def fit_transform(self, X: np.ndarray, y=None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class SoftSVMClassifier:
    """
    Wrapper SVC (RBF Kernel) yang menyediakan predict_proba() secara instan via softmax
    pada decision_function sehingga kompatibel penuh dengan GUI dan predict.py.
    """

    def __init__(self, C: float = 5.0, gamma: str = "scale", random_state: int = 42):
        self.C = C
        self.gamma = gamma
        self.random_state = random_state
        self.svm = SVC(
            kernel="rbf", C=C, gamma=gamma,
            class_weight="balanced", random_state=random_state
        )
        self.classes_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.svm.fit(X, y)
        self.classes_ = self.svm.classes_
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.svm.decision_function(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _softmax(self.svm.decision_function(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.svm.predict(X)


class EnsemblePatternClassifier:
    """
    Pengklasifikasi ensemble soft-voting cepat yang menggabungkan:
    - Support Vector Machine (RBF Kernel, C=5.0)
    - Multinomial Logistic Regression (L2, C=2.0)
    - Extra Trees Classifier (300 trees)
    """

    def __init__(self, random_state: int = 42, pretrained_svm=None):
        self.random_state = random_state
        self._svm_is_pretrained = pretrained_svm is not None
        self.svm = (
            pretrained_svm
            if pretrained_svm is not None
            else SoftSVMClassifier(C=5.0, gamma="scale", random_state=random_state)
        )
        self.logreg = LogisticRegression(
            C=2.0, max_iter=500, random_state=random_state
        )
        self.et = ExtraTreesClassifier(
            n_estimators=300, max_depth=24, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=random_state
        )
        self.weights = (0.65, 0.25, 0.10)
        self.classes_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.classes_ = np.unique(y)
        if not self._svm_is_pretrained:
            self.svm.fit(X, y)
        self.logreg.fit(X, y)
        self.et.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_svm = _softmax(self.svm.decision_function(X))
        p_lr = self.logreg.predict_proba(X)
        p_et = self.et.predict_proba(X)
        w1, w2, w3 = self.weights
        return w1 * p_svm + w2 * p_lr + w3 * p_et

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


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
    class_names: list[str],
    include_ensemble: bool = True,
) -> dict:
    """
    Melatih arsitektur pengklasifikasi pola (SVM, Random Forest, dan Ensemble)
    lalu mengembalikan dictionary hasil evaluasi lengkap.
    """
    models = {
        "SVM": SoftSVMClassifier(C=5.0, gamma="scale", random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=24, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=42
        ),
    }
    if include_ensemble:
        models["Ensemble"] = EnsemblePatternClassifier(random_state=42)

    results = {}
    label_ids = list(range(len(class_names)))
    for name, model in models.items():
        if name == "Ensemble" and "SVM" in results:
            model = EnsemblePatternClassifier(random_state=42, pretrained_svm=results["SVM"]["model"])
        model.fit(X_train_scaled, y_train)

        if name == "Ensemble" and "SVM" in results:
            p_svm = results["SVM"]["y_proba"]
            p_lr = model.logreg.predict_proba(X_test_scaled)
            p_et = model.et.predict_proba(X_test_scaled)
            w1, w2, w3 = model.weights
            y_proba = w1 * p_svm + w2 * p_lr + w3 * p_et
            y_pred = model.classes_[np.argmax(y_proba, axis=1)]
        else:
            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=label_ids)
        report = classification_report(
            y_test, y_pred,
            labels=label_ids,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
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
            "classification_report": report,
        }

    return results
