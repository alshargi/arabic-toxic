from .classifier import classify, predict_proba

__version__ = "0.2.1"

def classify_many(texts):
    return [classify(t) for t in texts]

def is_toxic(text):
    return bool(classify(text).get("is_toxic", False))

__all__ = ["classify", "predict_proba", "classify_many", "is_toxic"]
