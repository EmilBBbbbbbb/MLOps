from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from torch.utils.data import DataLoader
from tqdm import tqdm

from mlops.metrics import accuracy


class DenseBlock(nn.Module):
    """A dense neural network block consisting of a Linear layer followed by ReLU."""

    def __init__(self, in_features: int = 28 * 28, out_features: int = 128) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.relu(self.linear(x)))


class Neural_Numbers(nn.Module):
    """Feed-forward neural network for digit classification."""

    def __init__(
        self,
        input_dim: int = 28 * 28,
        hidden_dim: int = 128,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.block = DenseBlock(input_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.model = nn.Sequential(
            self.flatten,
            self.block,
            self.classifier,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.model(x))


def train(
    X: DataLoader,
    epochs: int = 4,
    lr: float = 0.001,
    momentum: float = 0.9,
    model: Neural_Numbers | None = None,
) -> Neural_Numbers:
    """Train Neural_Numbers model on given DataLoader.

    Args:
        X: DataLoader containing (image, label) batches.
        epochs: Number of training epochs.
        lr: Learning rate for SGD.
        momentum: Momentum for SGD optimizer.
        model: Optional pre-existing Neural_Numbers instance.

    Returns:
        Trained Neural_Numbers model.
    """
    if model is None:
        model = Neural_Numbers()

    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    for epoch in range(epochs):
        logger.info(f"Epoch: {epoch + 1}")
        loss_val = 0.0
        accuracy_val = 0.0
        batch_count = len(X)

        for img, label in (pbar := tqdm(X, desc=f"Epoch {epoch + 1}")):
            optimizer.zero_grad()

            if label.ndim == 1:
                label_target = F.one_hot(label, 10).float()
            else:
                label_target = label.float()

            pred = model(img)

            loss = loss_function(pred, label_target)

            loss_item = loss.item()
            loss_val += loss_item

            accuracy_item = accuracy(pred, label_target)
            accuracy_val += accuracy_item
            pbar.set_description(f"loss: {loss_item:.4f} accuracy: {accuracy_item:.3f}")
            loss.backward()
            optimizer.step()

        if batch_count > 0:
            logger.info(f"Loss: {loss_val / batch_count:.4f}")
            logger.info(f"Accuracy: {accuracy_val / batch_count:.3f}")

    return model
