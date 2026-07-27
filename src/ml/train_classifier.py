"""
Document classification pipeline using scikit-learn TF-IDF (feature
engineering) + a Keras 3 neural network (Dense layers) running on the
PyTorch backend.

Stages:
1. Data preprocessing   -> dataset_prep.load_dataset()
2. Feature engineering  -> scikit-learn TfidfVectorizer
3. Model training       -> Keras Sequential (Dense/Dropout/Softmax)
4. Model evaluation     -> held-out split, accuracy + classification report
5. Model persistence    -> .keras model + pickled TF-IDF vectorizer + labels json
6. Prediction API       -> src/ml/predictor.py
"""
import os
os.environ.setdefault("KERAS_BACKEND", "torch")

import json
import pickle

import numpy as np
import keras
from keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

from config.settings import settings
from src.ml.dataset_prep import load_dataset, CATEGORIES


def build_model(input_dim: int, num_classes: int) -> keras.Model:
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train_and_save(dataset_path: str = None, max_features: int = 5000, epochs: int = 15):
    dataset_path = dataset_path or os.path.join(settings.dataset_dir, "training_data.csv")
    texts, labels = load_dataset(dataset_path)

    # --- Feature engineering ---
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts).toarray().astype("float32")

    label_encoder = LabelEncoder()
    label_encoder.fit(CATEGORIES)
    y = label_encoder.transform(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Model training ---
    model = build_model(input_dim=X.shape[1], num_classes=len(label_encoder.classes_))
    model.fit(X_train, y_train, validation_split=0.15, epochs=epochs, batch_size=16, verbose=2)

    # --- Evaluation ---
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    report = classification_report(y_test, y_pred, target_names=label_encoder.classes_, zero_division=0)
    print(f"\nTest accuracy: {test_acc:.4f}")
    print(report)

    # --- Persistence ---
    os.makedirs(os.path.dirname(settings.model_path), exist_ok=True)
    model.save(settings.model_path)

    with open(settings.tokenizer_path, "wb") as f:
        pickle.dump(vectorizer, f)

    with open(settings.labels_path, "w") as f:
        json.dump(list(label_encoder.classes_), f)

    return {
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "model_path": settings.model_path,
        "tokenizer_path": settings.tokenizer_path,
        "labels_path": settings.labels_path,
    }


if __name__ == "__main__":
    result = train_and_save()
    print("\nTraining complete.")
    print(json.dumps({k: v for k, v in result.items()}, indent=2))