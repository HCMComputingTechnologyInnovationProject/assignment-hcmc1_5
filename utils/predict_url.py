import re
import numpy as np
from urllib.parse import urlparse
import tldextract
from scipy.sparse import hstack, csr_matrix


def _ensure_lr_multi_class_compat(model):
    try:
        from sklearn.linear_model import LogisticRegression
    except Exception:
        LogisticRegression = None

    if LogisticRegression is not None and isinstance(model, LogisticRegression):
        if not hasattr(model, "multi_class"):
            model.multi_class = "auto"

    # Walk nested estimators (e.g. VotingClassifier -> LogisticRegression).
    for attr in ("estimators_", "estimators"):
        estimators = getattr(model, attr, None)
        if estimators is not None and len(estimators) > 0:
            for item in estimators:
                est = item[1] if isinstance(item, tuple) and len(item) == 2 else item
                if est is not None:
                    _ensure_lr_multi_class_compat(est)


def _normalize_url_input(url):
    """Accept scalar-like values and return a clean URL string."""
    if isinstance(url, np.ndarray):
        if url.size != 1:
            raise ValueError("url must be a single string value, not an array of multiple values")
        url = url.item()
    return str(url)

def remove_domain(url):
    parsed = urlparse(url)
    return parsed.path + "?" + parsed.query

def extract_url_features_single(url):
    parsed = urlparse(url)
    ext = tldextract.extract(url)

    return [
        len(url),
        len(parsed.netloc),
        len(parsed.path),
        sum(c.isdigit() for c in url),
        len(re.findall(r'[!@#$%^&*(),.?":{}|<>]', url)),
        ext.subdomain.count('.') + 1 if ext.subdomain else 0
    ]

def predict_url(url, model, scaler=None, tfidf=None, threshold=0.67):
    if scaler is None or tfidf is None:
        raise ValueError(
            "predict_url requires both 'scaler' and 'tfidf'. "
            "Call it as: predict_url(url, model, scaler=scaler, tfidf=tfidf)."
        )

    url = _normalize_url_input(url)
    _ensure_lr_multi_class_compat(model)

    numeric = np.array(extract_url_features_single(url)).reshape(1, -1)
    numeric_scaled = scaler.transform(numeric)
    numeric_sparse = csr_matrix(numeric_scaled)

    url_no_domain = remove_domain(url)
    tfidf_vec = tfidf.transform([str(url_no_domain)])

    X_input = hstack([numeric_sparse, tfidf_vec])

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_input)[0][1]
        pred = 1 if proba < 0.8 else 0
        return pred, proba

    elif hasattr(model, "decision_function"):
        score = model.decision_function(X_input)[0]
        pred = 1 if score < threshold else 0
        return pred, score

    else:
        pred = model.predict(X_input)[0]
        return pred, None