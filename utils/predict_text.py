import numpy as np
from scipy.sparse import hstack


def extract_features(text):

    num_urls = text.count("http")
    num_emails = text.count("@")
    num_phone = 0

    spam_keyword_count = sum(
        word in text.lower()
        for word in ["free","win","urgent","click","offer","winner","limited"]
    )

    exclamation_count = text.count("!")

    url_domain_len = 0
    url_digit_count = 0
    url_entropy = 0
    url_shortener = 0
    url_suspicious_tld = 0
    url_has_ip = 0

    phone_len = 0
    phone_sequential = 0
    phone_repeated = 0

    email_domain_len = 0
    email_entropy = 0
    email_suspicious = 0

    return np.array([[
        num_urls,
        num_emails,
        num_phone,
        spam_keyword_count,
        exclamation_count,
        url_domain_len,
        url_digit_count,
        url_entropy,
        url_shortener,
        url_suspicious_tld,
        url_has_ip,
        phone_len,
        phone_sequential,
        phone_repeated,
        email_domain_len,
        email_entropy,
        email_suspicious
    ]])

def prepare_input(text, tfidf_vectorizer):
    
    text_vec = tfidf_vectorizer.transform([text])
    num_vec = extract_features(text)

    return hstack([text_vec, num_vec])

def predict_voting(text, checkpoint):

    tfidf_vectorizer = checkpoint["tfidf_vectorizer"]
    model = checkpoint["model"]
    threshold = checkpoint["threshold"]

    if not hasattr(model, "multi_class"):
        model.multi_class = "auto"

    final_input = prepare_input(text, tfidf_vectorizer)

    prob = model.predict_proba(final_input)[0,1]

    return int(prob >= threshold)


def predict_boosting(text, checkpoint):

    tfidf_vectorizer = checkpoint["tfidf_vectorizer"]

    model1 = checkpoint["model1"]
    model2 = checkpoint["model2"]
    model3 = checkpoint["model3"]

    w1, w2, w3 = checkpoint["weights"]
    threshold = checkpoint["threshold"]

    final_input = prepare_input(text, tfidf_vectorizer)

    p1 = model1.predict_proba(final_input)[0,1]
    p2 = model2.predict(final_input)[0]
    p3 = model3.predict(final_input)[0]

    final_prob = w1*p1 + w2*p2 + w3*p3

    return int(final_prob >= threshold)


def predict_text_classification(text, model, tfidf_vectorizer, threshold):

    text_vec = tfidf_vectorizer.transform([text])
    num_vec = extract_features(text)

    final_input = hstack([text_vec, num_vec])

    if hasattr(model, 'predict_proba'):
        prob = model.predict_proba(final_input)[0][1]
    else:
        decision = model.decision_function(final_input)[0]
        prob = 1 / (1 + np.exp(-decision))  # sigmoid

    pred = 1 if prob >= threshold else 0

    return pred


def predict_text_regression(text, model, tfidf_vectorizer, threshold):

    text_vec = tfidf_vectorizer.transform([text])
    num_vec = extract_features(text)

    final_input = hstack([text_vec, num_vec])

    score = model.predict(final_input)[0]

    pred = 1 if score >= threshold else 0

    return pred

def predict_text_with_decision_function(text, model, tfidf_vectorizer, threshold=0.67):

    text_vec = tfidf_vectorizer.transform([text])
    num_vec = extract_features(text)

    final_input = hstack([text_vec, num_vec])

    score = model.decision_function(final_input)[0]

    prob = 1 / (1 + np.exp(-score))

    pred = 1 if prob >= threshold else 0

    return pred