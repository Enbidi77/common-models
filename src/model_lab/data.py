"""Build small datasets and keep their test examples out of training."""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEQUENCE_LENGTH = 12
VOCAB_SIZE = 8


@dataclass(frozen=True)
class Split:
    features: torch.Tensor
    targets: torch.Tensor


@dataclass(frozen=True)
class Dataset:
    train: Split
    validation: Split
    test: Split


def split_dataset(features: np.ndarray, targets: np.ndarray, seed: int, *, stratify: bool) -> Dataset:
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features, targets, test_size=0.30, random_state=seed,
        stratify=targets if stratify else None,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_holdout, y_holdout, test_size=0.50, random_state=seed,
        stratify=y_holdout if stratify else None,
    )
    return Dataset(
        Split(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        Split(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        Split(torch.from_numpy(x_test), torch.from_numpy(y_test)),
    )


def regression_data(seed: int) -> Dataset:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(1_000, 3)).astype(np.float32)
    coefficients = np.array([3.0, -2.0, 0.5], dtype=np.float32)
    noise = rng.normal(scale=0.25, size=len(features)).astype(np.float32)
    targets = features @ coefficients + 1.5 + noise
    return split_dataset(features, targets, seed, stratify=False)


def digits_data(seed: int) -> Dataset:
    digits = load_digits()
    # Shape: [example, channel, height, width]. The known pixel range is 0–16.
    images = digits.images[:, None, :, :].astype(np.float32) / 16.0
    labels = digits.target.astype(np.int64)
    return split_dataset(images, labels, seed, stratify=True)


def sequence_split(rng: np.random.Generator, pair_count: int) -> Split:
    tokens = rng.integers(2, VOCAB_SIZE, size=(pair_count, SEQUENCE_LENGTH), dtype=np.int64)
    # Map a draw from 0..length-2 onto all positions except the first marker.
    first = rng.integers(SEQUENCE_LENGTH, size=pair_count)
    second = rng.integers(SEQUENCE_LENGTH - 1, size=pair_count)
    second += second >= first
    earlier = np.minimum(first, second)
    later = np.maximum(first, second)
    rows = np.arange(pair_count)

    # Each pair shares every filler token and differs only in marker order.
    reversed_tokens = tokens.copy()
    tokens[rows, earlier], tokens[rows, later] = 0, 1
    reversed_tokens[rows, earlier], reversed_tokens[rows, later] = 1, 0
    features = np.concatenate((tokens, reversed_tokens))
    targets = np.repeat([1, 0], pair_count).astype(np.int64)
    order = rng.permutation(len(targets))
    return Split(torch.from_numpy(features[order]), torch.from_numpy(targets[order]))


def sequence_data(seed: int) -> Dataset:
    rng = np.random.default_rng(seed)
    return Dataset(sequence_split(rng, 1_400), sequence_split(rng, 300), sequence_split(rng, 300))


DATASETS = {"regression": regression_data, "digits": digits_data, "sequence": sequence_data}
