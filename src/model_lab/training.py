"""Run optimization and evaluate the same loss on held-out batches."""

import math

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model_lab.data import Split


def batches(split: Split, batch_size: int, shuffle_seed: int | None = None) -> DataLoader:
    generator = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
    return DataLoader(
        TensorDataset(split.features, split.targets),
        batch_size=batch_size,
        shuffle=shuffle_seed is not None,
        generator=generator,
    )


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    examples = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        predictions = model(inputs)
        loss = loss_fn(predictions, targets)
        loss.backward()
        optimizer.step()

        # Weight each batch by its sample count, including the final short batch.
        total_loss += loss.item() * len(targets)
        examples += len(targets)
    return total_loss / examples


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    examples = 0
    correct = 0
    classification = isinstance(loss_fn, nn.CrossEntropyLoss)
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        predictions = model(inputs)
        total_loss += loss_fn(predictions, targets).item() * len(targets)
        examples += len(targets)
        if classification:
            correct += (predictions.argmax(dim=1) == targets).sum().item()

    mean_loss = total_loss / examples
    if classification:
        return {"loss": mean_loss, "accuracy": correct / examples}
    return {"loss": mean_loss, "rmse": math.sqrt(mean_loss)}
