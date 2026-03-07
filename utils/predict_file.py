import ember
import lief
import numpy as np
import pefile
import joblib
from sklearn.feature_extraction import FeatureHasher


def _patch_lief_for_ember():
    # ember expects legacy lief exception names that may be missing.
    for attr in [
        "bad_format",
        "bad_file",
        "pe_error",
        "parser_error",
        "read_out_of_bound",
    ]:
        if not hasattr(lief, attr):
            setattr(lief, attr, RuntimeError)


def _patch_numpy_for_ember():
    # ember uses removed NumPy aliases like np.int on newer NumPy versions.
    if not hasattr(np, "int"):
        np.int = int


def _patch_featurehasher_for_ember():
    # sklearn now rejects a single string sample for input_type="string".
    if getattr(FeatureHasher, "_ember_string_patch", False):
        return

    original_transform = FeatureHasher.transform

    def _transform_compat(self, raw_X):
        if (
            getattr(self, "input_type", None) == "string"
            and isinstance(raw_X, (list, tuple))
            and len(raw_X) == 1
            and isinstance(raw_X[0], str)
        ):
            raw_X = [[raw_X[0]]]
        return original_transform(self, raw_X)

    FeatureHasher.transform = _transform_compat
    FeatureHasher._ember_string_patch = True


def is_pe_file(path):
    try:
        pefile.PE(path)
        return True
    except:
        return False


def preprocess_features(features, selector, drop_cols, scaler):
    X = np.asarray(features).reshape(1, -1)

    selected_mask = selector.get_support()
    X = X[:, selected_mask]

    # `drop_cols` may be saved as column names (training DataFrame) or indices.
    if drop_cols:
        first = next(iter(drop_cols))

        if isinstance(first, str) and hasattr(selector, "feature_names_in_"):
            selected_names = np.asarray(selector.feature_names_in_)[selected_mask]

            if hasattr(scaler, "feature_names_in_"):
                expected_names = set(map(str, scaler.feature_names_in_))
                keep_mask = [str(name) in expected_names for name in selected_names]
            else:
                drop_name_set = set(map(str, drop_cols))
                keep_mask = [str(name) not in drop_name_set for name in selected_names]

            X = X[:, keep_mask]
        else:
            drop_idx_set = set(int(i) for i in drop_cols)
            keep_indices = [i for i in range(X.shape[1]) if i not in drop_idx_set]
            X = X[:, keep_indices]

    expected_features = getattr(scaler, "n_features_in_", None)
    if expected_features is not None and X.shape[1] != expected_features:
        if X.shape[1] > expected_features:
            X = X[:, :expected_features]
        else:
            raise ValueError(
                f"Feature vector has {X.shape[1]} features, but scaler expects "
                f"{expected_features}."
            )

    X = scaler.transform(X)

    return X


def predict_file(file_path, model, selector, drop_cols, scaler, threshold=0.67):

    if not is_pe_file(file_path):
        raise ValueError("Not a PE file")

    _patch_lief_for_ember()
    _patch_numpy_for_ember()
    _patch_featurehasher_for_ember()
    extractor = ember.PEFeatureExtractor()

    with open(file_path, "rb") as f:
        bytez = f.read()

    features = extractor.feature_vector(bytez)

    X = preprocess_features(features, selector, drop_cols, scaler)

    prob = model.predict_proba(X)[0,1]
    pred = int(prob > threshold)

    return pred, prob