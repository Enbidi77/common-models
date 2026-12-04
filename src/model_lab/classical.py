"""Use scikit-learn to fit a supervised and an unsupervised baseline."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, adjusted_rand_score

from model_lab.data import Dataset, Split

CLASSICAL_MODELS = ("random-forest", "kmeans")


def pixels(split: Split) -> np.ndarray:
    return split.features.flatten(start_dim=1).numpy()


def fit_baseline(name: str, data: Dataset, seed: int) -> dict[str, dict[str, float]]:
    if name == "random-forest":
        estimator = RandomForestClassifier(n_estimators=100, random_state=seed)
        estimator.fit(pixels(data.train), data.train.targets.numpy())
        metric_name, score = "accuracy", accuracy_score
    else:
        estimator = KMeans(n_clusters=10, n_init=10, random_state=seed)
        estimator.fit(pixels(data.train))
        # ARI compares partitions without assuming cluster IDs match class labels.
        metric_name, score = "adjusted_rand_index", adjusted_rand_score

    return {
        name: {metric_name: float(score(split.targets.numpy(), estimator.predict(pixels(split))))}
        for name, split in (("validation", data.validation), ("test", data.test))
    }
