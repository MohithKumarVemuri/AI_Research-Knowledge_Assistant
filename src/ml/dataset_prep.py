"""
Dataset preparation for the TensorFlow document classifier.

For a real submission you'd use a scraped/labeled dataset of arXiv abstracts
or similar. To keep this runnable offline/out-of-the-box, this module ships a
small hand-built synthetic dataset covering the 7 categories from the brief.
Swap `load_dataset()` for a CSV loader once you have real labeled data —
the training pipeline doesn't care where the (text, label) pairs come from.
"""
import os
import csv
import random
from typing import List, Tuple

CATEGORIES = [
    "Artificial Intelligence",
    "Machine Learning",
    "Computer Vision",
    "Natural Language Processing",
    "Robotics",
    "Cyber Security",
    "Cloud Computing",
]

# A handful of representative seed sentences per category. In training we
# generate many samples by recombining these fragments, which is enough to
# demonstrate a working pipeline end-to-end.
SEED_TEXT = {
    "Artificial Intelligence": [
        "This paper explores general intelligent agents capable of reasoning across multiple domains.",
        "We propose a cognitive architecture combining symbolic reasoning with neural perception.",
        "The system demonstrates planning and decision making under uncertainty using an AI agent.",
        "Our approach models knowledge representation and automated reasoning for expert systems.",
    ],
    "Machine Learning": [
        "We present a supervised learning algorithm that improves generalization on tabular data.",
        "The paper introduces a gradient boosting method for regression and classification tasks.",
        "We evaluate feature engineering techniques and cross-validation strategies for model selection.",
        "Our ensemble method reduces variance while maintaining low bias across training folds.",
    ],
    "Computer Vision": [
        "We propose a convolutional neural network for object detection in aerial imagery.",
        "The model performs semantic segmentation on medical scans using an encoder-decoder architecture.",
        "Our method improves image classification accuracy using data augmentation and transfer learning.",
        "This work addresses pose estimation and optical flow for video understanding tasks.",
    ],
    "Natural Language Processing": [
        "We introduce a transformer-based model for text summarization and question answering.",
        "The paper studies named entity recognition and part-of-speech tagging across languages.",
        "Our system performs sentiment analysis and topic modeling on large text corpora.",
        "We present a retrieval-augmented generation pipeline for grounded conversational responses.",
    ],
    "Robotics": [
        "This paper presents a motion planning algorithm for autonomous mobile robots.",
        "We design a manipulator control system using inverse kinematics and force feedback.",
        "The robot uses SLAM to build a map while localizing itself in an unknown environment.",
        "Our approach coordinates multi-robot systems for warehouse automation tasks.",
    ],
    "Cyber Security": [
        "We analyze intrusion detection systems using network traffic anomaly detection.",
        "This work presents a framework for malware classification using static and dynamic analysis.",
        "The paper studies vulnerability assessment and penetration testing methodologies.",
        "Our system detects phishing attacks using URL and content-based features.",
    ],
    "Cloud Computing": [
        "We propose a resource allocation strategy for containerized workloads in Kubernetes clusters.",
        "This paper studies auto-scaling policies for microservices deployed on cloud infrastructure.",
        "Our approach optimizes cost and latency for serverless function scheduling.",
        "The work presents a multi-tenant architecture for scalable distributed cloud storage.",
    ],
}


def generate_synthetic_dataset(samples_per_category: int = 60) -> List[Tuple[str, str]]:
    """Combine seed sentences into slightly varied multi-sentence 'abstracts'."""
    random.seed(42)
    rows = []
    for category, seeds in SEED_TEXT.items():
        for _ in range(samples_per_category):
            k = random.choice([2, 3])
            picked = random.sample(seeds, k=min(k, len(seeds)))
            text = " ".join(picked)
            rows.append((text, category))
    random.shuffle(rows)
    return rows


def save_dataset_csv(path: str, samples_per_category: int = 60):
    rows = generate_synthetic_dataset(samples_per_category)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    return path


def load_dataset(path: str) -> Tuple[List[str], List[str]]:
    """Load (texts, labels) from CSV, generating a synthetic one if missing."""
    if not os.path.exists(path):
        save_dataset_csv(path)

    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"])
            labels.append(row["label"])
    return texts, labels
