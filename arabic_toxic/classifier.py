# -*- coding: utf-8 -*-
"""Arabic toxic content classification.

The model is a multi-label Arabic text classifier trained for:
Appearance, Cussing, Hatred, NOT, Racial, Sexual, Violence.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from typing import Dict, Iterable, List, Union, Any
import re

import joblib
import numpy as np


_ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652]")


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text using the same preprocessing used during training."""
    text = str(text)
    text = re.sub(_ARABIC_DIACRITICS, "", text)
    text = text.replace("\u0640", "")
    text = re.sub(r"[إأآٱا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ؤ", "و", text)
    text = re.sub(r"ئ", "ي", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"http\S+|www\.\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)
    text = re.sub(r"#", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=1)
def _load_bundle() -> Dict[str, Any]:
    model_path = files("arabic_toxic").joinpath("models/arabic_toxic_model.joblib")
    return joblib.load(model_path)


def labels() -> List[str]:
    """Return the model label names."""
    return list(_load_bundle()["labels"])


def _as_list(texts: Union[str, Iterable[str]]) -> List[str]:
    if isinstance(texts, str):
        return [texts]
    return [str(t) for t in texts]


def predict_proba(texts: Union[str, Iterable[str]]) -> Union[Dict[str, float], List[Dict[str, float]]]:
    """Return label probability scores as percentages.

    If a single string is provided, returns one dictionary.
    If an iterable is provided, returns a list of dictionaries.
    """
    single = isinstance(texts, str)
    items = _as_list(texts)
    bundle = _load_bundle()
    pipeline = bundle["pipeline"]
    label_names = bundle["labels"]

    normalized = [normalize_arabic(t) for t in items]
    scores = pipeline.predict_proba(normalized) * 100.0

    output = [
        {label: round(float(score), 3) for label, score in sorted(zip(label_names, row), key=lambda x: x[1], reverse=True)}
        for row in scores
    ]
    return output[0] if single else output


def classify(text: str, threshold: float | None = None) -> Dict[str, Any]:
    """Classify one Arabic text.

    Returns:
        {
          "text": original text,
          "labels": labels above threshold,
          "top_label": highest scoring label,
          "is_toxic": boolean,
          "scores": label scores as percentages
        }

    If threshold is None, tuned per-label thresholds are used.
    If no toxic label passes the threshold, the result falls back to NOT.
    If toxic labels pass the threshold, NOT is removed because the training data treats NOT as exclusive.
    """
    bundle = _load_bundle()
    label_names = bundle["labels"]
    thresholds = np.array(bundle["thresholds"], dtype=float)
    if threshold is not None:
        thresholds = np.full(len(label_names), float(threshold))

    pipeline = bundle["pipeline"]
    normalized = normalize_arabic(text)
    row = pipeline.predict_proba([normalized])[0]

    selected = [label for label, score, th in zip(label_names, row, thresholds) if score >= th]

    if "NOT" in selected and len(selected) > 1:
        selected = [label for label in selected if label != "NOT"]

    if not selected:
        selected = ["NOT"]

    # top_label is the strongest selected label. If no toxic label passed thresholds,
    # top_label is NOT even if another label had the highest raw score below threshold.
    selected_scores = {label: row[label_names.index(label)] for label in selected}
    top_label = max(selected_scores.items(), key=lambda x: x[1])[0]

    scores = {
        label: round(float(score * 100.0), 3)
        for label, score in sorted(zip(label_names, row), key=lambda x: x[1], reverse=True)
    }

    return {
        "text": text,
        "labels": selected,
        "top_label": top_label,
        "is_toxic": any(label != "NOT" for label in selected),
        "scores": scores,
    }


def classify_many(texts: Iterable[str], threshold: float | None = None) -> List[Dict[str, Any]]:
    """Classify many Arabic texts."""
    return [classify(text, threshold=threshold) for text in texts]
