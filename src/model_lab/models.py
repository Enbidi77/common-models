"""PyTorch architectures and per-lesson training defaults."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from model_lab.data import SEQUENCE_LENGTH, VOCAB_SIZE


class LinearRegression(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(3, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Match the target shape [batch] so MSE cannot broadcast across examples.
        return self.linear(features).squeeze(-1)


def logistic_regression() -> nn.Module:
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 10))


def multilayer_perceptron() -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )


def convolutional_network() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        # Two pooling operations reduce each 8×8 channel to 2×2.
        nn.Flatten(),
        nn.Linear(32 * 2 * 2, 10),
    )


class GRUClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, 16)
        self.gru = nn.GRU(input_size=16, hidden_size=32, batch_first=True)
        self.classifier = nn.Linear(32, 2)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(self.embedding(tokens))
        return self.classifier(hidden[-1])


class TransformerClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        width = 32
        self.token_embedding = nn.Embedding(VOCAB_SIZE, width)
        self.position_embedding = nn.Embedding(SEQUENCE_LENGTH, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=64, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.classifier = nn.Linear(width, 2)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(tokens.size(1), device=tokens.device)
        embeddings = self.token_embedding(tokens) + self.position_embedding(positions)
        encoded = self.encoder(embeddings)
        return self.classifier(encoded.mean(dim=1))


@dataclass(frozen=True)
class Lesson:
    dataset: str
    build: Callable[[], nn.Module]
    epochs: int
    learning_rate: float


TORCH_LESSONS = {
    "linear": Lesson("regression", LinearRegression, 25, 0.03),
    "logistic": Lesson("digits", logistic_regression, 15, 0.01),
    "mlp": Lesson("digits", multilayer_perceptron, 18, 0.003),
    "cnn": Lesson("digits", convolutional_network, 18, 0.003),
    "gru": Lesson("sequence", GRUClassifier, 15, 0.003),
    "transformer": Lesson("sequence", TransformerClassifier, 18, 0.003),
}
