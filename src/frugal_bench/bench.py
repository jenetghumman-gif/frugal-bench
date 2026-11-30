"""Run candidate models on one dataset and measure accuracy, time and CO2.

Energy is estimated from runtime and an assumed power draw unless CodeCarbon is
installed and switched on. Either way these are estimates, not lab measurements.
"""
from __future__ import annotations

import importlib.util
import os
import platform
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ASSUMED_WATTS = 15.0  # rough laptop-CPU draw used when CodeCarbon is off
GRID_G_PER_KWH = 475.0  # world-average grid intensity CodeCarbon falls back to


@dataclass
class Result:
    name: str
    accuracy: float
    train_s: float
    predict_s_per_1k: float
    co2_g: float  # training plus predicting the test set, median of the runs
    co2_g_min: float
    co2_g_max: float
    co2_g_per_1k: float  # predicting only, per 1,000 items
    method: str  # "estimate" or "codecarbon"
    hardware: str


def hardware() -> str:
    return f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs"


def _start_tracker(use_codecarbon: bool):
    if not use_codecarbon:
        return None
    try:
        from codecarbon import EmissionsTracker

        tracker = EmissionsTracker(save_to_file=False, log_level="error", measure_power_secs=1)
        tracker.start()
        return tracker
    except Exception:
        return None


def _stop_tracker(tracker) -> float:
    if tracker is None:
        return 0.0
    try:
        tracker.stop()
        return float(tracker.final_emissions_data.energy_consumed or 0.0)
    except Exception:
        return 0.0


def measure(fn, use_codecarbon: bool = False):
    """Run fn() and return (result, seconds, kwh, method)."""
    tracker = _start_tracker(use_codecarbon)
    start = time.perf_counter()
    result = fn()
    seconds = max(time.perf_counter() - start, 1e-9)
    kwh = _stop_tracker(tracker)
    if kwh > 0:
        return result, seconds, kwh, "codecarbon"
    return result, seconds, ASSUMED_WATTS * seconds / 3.6e6, "estimate"


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """Optional Hugging Face candidate: sentence embeddings, then a simple classifier."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not hasattr(self, "_model"):
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model.encode(list(X), show_progress_bar=False)


def candidates() -> dict:
    """The models to compare, from cheapest to heaviest."""
    models = {
        "TF-IDF + Naive Bayes": make_pipeline(TfidfVectorizer(), MultinomialNB()),
        "TF-IDF + Logistic Regression": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000)
        ),
        "TF-IDF + Linear SVM": make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LinearSVC()),
    }
    if importlib.util.find_spec("sentence_transformers"):
        models["MiniLM embeddings + Logistic Regression"] = make_pipeline(
            SentenceEmbedder(), LogisticRegression(max_iter=1000)
        )
    return models


def run_benchmark(
    texts,
    labels,
    models=None,
    repeats: int = 3,
    test_size: float = 0.25,
    seed: int = 0,
    use_codecarbon: bool = False,
) -> list[Result]:
    """Train and test every model on the same split, on this machine, in this session."""
    texts, labels = list(texts), list(labels)
    counts = Counter(labels)
    if len(texts) != len(labels) or len(texts) < 20:
        raise ValueError("Need at least 20 rows, with one label per text.")
    if len(counts) < 2:
        raise ValueError("Need at least two different labels.")
    stratify = labels if min(counts.values()) >= 2 else None
    x_tr, x_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=stratify
    )

    results = []
    for name, estimator in (models or candidates()).items():
        co2, per_1k, train_s, predict_s, accuracy, method = [], [], [], [], 0.0, "estimate"
        for _ in range(max(1, repeats)):
            model = clone(estimator)
            _, t_s, t_kwh, m1 = measure(lambda m=model: m.fit(x_tr, y_tr), use_codecarbon)
            pred, p_s, p_kwh, m2 = measure(lambda m=model: m.predict(x_te), use_codecarbon)
            accuracy = float(accuracy_score(y_te, pred))
            co2.append((t_kwh + p_kwh) * GRID_G_PER_KWH)
            per_1k.append(p_kwh * GRID_G_PER_KWH / len(x_te) * 1000)
            train_s.append(t_s)
            predict_s.append(p_s / len(x_te) * 1000)
            method = "codecarbon" if "codecarbon" in (m1, m2) else "estimate"
        results.append(
            Result(
                name=name,
                accuracy=accuracy,
                train_s=statistics.median(train_s),
                predict_s_per_1k=statistics.median(predict_s),
                co2_g=statistics.median(co2),
                co2_g_min=min(co2),
                co2_g_max=max(co2),
                co2_g_per_1k=statistics.median(per_1k),
                method=method,
                hardware=hardware(),
            )
        )
    return results


def monthly_co2_kg(result: Result, items_per_month: int) -> float:
    """Estimated CO2 from predicting `items_per_month` items (training excluded)."""
    return result.co2_g_per_1k * items_per_month / 1000 / 1000


_POSITIVE = ["great", "excellent", "love", "fantastic", "reliable", "smooth", "helpful"]
_NEGATIVE = ["terrible", "awful", "hate", "broken", "slow", "useless", "buggy"]
_TOPICS = ["the app", "my order", "support", "delivery", "the update", "checkout", "the price"]


def make_sample(n: int = 800, seed: int = 0, noise: float = 0.03):
    """Synthetic product reviews with some mixed signals and flipped labels."""
    rng = random.Random(seed)
    texts, labels = [], []
    for _ in range(n):
        label = rng.choice(["positive", "negative"])
        same, other = (_POSITIVE, _NEGATIVE) if label == "positive" else (_NEGATIVE, _POSITIVE)
        words = [rng.choice(_TOPICS), rng.choice(same), rng.choice(_TOPICS)]
        if rng.random() < 0.1:
            words.append(rng.choice(other))
        rng.shuffle(words)
        if rng.random() < noise:
            label = "negative" if label == "positive" else "positive"
        texts.append(" ".join(words))
        labels.append(label)
    return texts, labels
