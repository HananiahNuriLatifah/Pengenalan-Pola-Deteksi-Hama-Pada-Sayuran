import os
import sys
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def test_feature_extractor():
    from src.feature_extractor import (
        extract_color_features,
        extract_texture_glcm,
        extract_shape_hu_moments,
        extract_all_features,
        get_feature_names
    )

    # Generate synthetic image 128x128x3
    np.random.seed(42)
    synthetic_img = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
    gray = synthetic_img[:, :, 0]

    color_feats = extract_color_features(synthetic_img)
    assert isinstance(color_feats, np.ndarray), "Color features must be numpy array"
    assert not np.isnan(color_feats).any(), "Color features contains NaN"
    assert not np.isinf(color_feats).any(), "Color features contains Inf"

    texture_feats = extract_texture_glcm(gray)
    assert isinstance(texture_feats, np.ndarray), "Texture features must be numpy array"
    assert len(texture_feats) == 5, f"Expected 5 GLCM features, got {len(texture_feats)}"
    assert not np.isnan(texture_feats).any(), "Texture features contains NaN"

    shape_feats = extract_shape_hu_moments(gray)
    assert isinstance(shape_feats, np.ndarray), "Shape features must be numpy array"
    assert len(shape_feats) == 7, f"Expected 7 Hu Moments, got {len(shape_feats)}"
    assert not np.isnan(shape_feats).any(), "Shape features contains NaN"

    all_feats = extract_all_features(synthetic_img)
    feat_names = get_feature_names()
    assert len(all_feats) == len(feat_names), f"Feature length {len(all_feats)} != names length {len(feat_names)}"
    assert len(all_feats) == 2051, f"Expected 2051 hybrid features, got {len(all_feats)}"
    print(f"[TEST PASS] Feature extraction passed! Total features: {len(all_feats)}")

if __name__ == '__main__':
    test_feature_extractor()
