import numpy as np
import torch


def accuracy(pred: torch.Tensor, label: torch.Tensor) -> float:
    """Calculate classification accuracy between predicted logits and labels.

    Args:
        pred: Predicted logits or probabilities of shape (batch_size, num_classes).
        label: Target labels either as 1D class indices (batch_size,)
            or 2D one-hot encoded tensors (batch_size, num_classes).

    Returns:
        Accuracy as a float in the range [0.0, 1.0].
    """
    if pred.ndim != 2:
        raise ValueError(
            f"Predictions must be a 2D tensor of shape (batch_size, num_classes), got shape {pred.shape}"
        )

    if pred.shape[0] != label.shape[0]:
        raise ValueError(
            f"Batch size mismatch: pred has {pred.shape[0]} samples, label has {label.shape[0]} samples"
        )

    if pred.shape[0] == 0:
        return 0.0

    pred_classes = pred.detach().cpu().argmax(dim=1).numpy()

    if label.ndim == 1:
        true_classes = label.detach().cpu().numpy()
    elif label.ndim == 2:
        true_classes = label.detach().cpu().numpy().argmax(axis=1)
    else:
        raise ValueError(f"Labels must be 1D or 2D tensor, got shape {label.shape}")

    correct = pred_classes == true_classes
    return float(np.mean(correct))
