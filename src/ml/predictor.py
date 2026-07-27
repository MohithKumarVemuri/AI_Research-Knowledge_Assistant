"""
Loads the trained Keras model + TF-IDF vectorizer once, then serves
category predictions for newly uploaded documents.
"""
import os
os.environ.setdefault("KERAS_BACKEND", "torch")

import json
import pickle
from typing import Optional, Dict, Any

import numpy as np
import keras

from config.settings import settings


class DocumentClassifier:
    _model = None
    _vectorizer = None
    _labels = None

    @classmethod
    def _load(cls):
        if cls._model is None:
            if not os.path.exists(settings.model_path):
                raise FileNotFoundError(
                    f"No trained model found at {settings.model_path}. "
                    f"Run `python -m src.ml.train_classifier` first."
                )
            cls._model = keras.models.load_model(settings.model_path)
            with open(settings.tokenizer_path, "rb") as f:
                cls._vectorizer = pickle.load(f)
            with open(settings.labels_path) as f:
                cls._labels = json.load(f)

    @classmethod
    def predict(cls, text: str, max_chars: int = 4000) -> Optional[Dict[str, Any]]:
        try:
            cls._load()
        except FileNotFoundError:
            return None

        snippet = text[:max_chars]
        X = cls._vectorizer.transform([snippet]).toarray().astype("float32")
        probs = cls._model.predict(X, verbose=0)[0]
        idx = int(np.argmax(probs))
        return {
            "category": cls._labels[idx],
            "confidence": round(float(probs[idx]) * 100, 2),
            "all_scores": {label: round(float(p) * 100, 2) for label, p in zip(cls._labels, probs)},
        }