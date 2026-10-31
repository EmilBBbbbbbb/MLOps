import hypothesis.strategies as st
import numpy as np
import pytest
import torch
from hypothesis import given, settings

from mlops.metrics import accuracy


@pytest.mark.unit
def test_accuracy_perfect_match_1d() -> None:
    """Test accuracy calculation when all predictions match 1D targets."""
    pred = torch.tensor([[5.0, 1.0], [0.1, 4.0], [10.0, -1.0]])
    label = torch.tensor([0, 1, 0])
    acc = accuracy(pred, label)
    assert acc == pytest.approx(1.0)


@pytest.mark.unit
def test_accuracy_perfect_match_2d_one_hot() -> None:
    """Test accuracy calculation when labels are one-hot encoded."""
    pred = torch.tensor([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    label = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    acc = accuracy(pred, label)
    assert acc == pytest.approx(1.0)


@pytest.mark.unit
def test_accuracy_zero_match() -> None:
    """Test accuracy calculation when no predictions match targets."""
    pred = torch.tensor([[1.0, 5.0], [4.0, 0.1]])
    label = torch.tensor([0, 1])
    acc = accuracy(pred, label)
    assert acc == pytest.approx(0.0)


@pytest.mark.unit
def test_accuracy_half_match() -> None:
    """Test accuracy calculation with 50% matching rate."""
    pred = torch.tensor([[5.0, 1.0], [5.0, 1.0], [1.0, 5.0], [1.0, 5.0]])
    label = torch.tensor([0, 0, 0, 0])  # First two match, last two don't
    acc = accuracy(pred, label)
    assert acc == pytest.approx(0.5)


@pytest.mark.unit
def test_accuracy_empty_tensor() -> None:
    """Test accuracy with empty tensors returns 0.0 without crashing."""
    pred = torch.empty((0, 10))
    label = torch.empty((0,), dtype=torch.long)
    assert accuracy(pred, label) == 0.0


@pytest.mark.unit
def test_accuracy_invalid_pred_dimension() -> None:
    """Test that non-2D predictions raise ValueError."""
    with pytest.raises(ValueError, match="must be a 2D tensor"):
        accuracy(torch.randn(10), torch.zeros(10))

    with pytest.raises(ValueError, match="must be a 2D tensor"):
        accuracy(torch.randn(2, 3, 4), torch.zeros(2))


@pytest.mark.unit
def test_accuracy_batch_size_mismatch() -> None:
    """Test that mismatched batch sizes between pred and label raise ValueError."""
    pred = torch.randn(5, 10)
    label = torch.zeros(4, dtype=torch.long)
    with pytest.raises(ValueError, match="Batch size mismatch"):
        accuracy(pred, label)


@pytest.mark.unit
def test_accuracy_invalid_label_dimension() -> None:
    """Test that labels with more than 2 dimensions raise ValueError."""
    pred = torch.randn(2, 10)
    label = torch.zeros((2, 10, 1), dtype=torch.long)
    with pytest.raises(ValueError, match="Labels must be 1D or 2D"):
        accuracy(pred, label)


@pytest.mark.property
@given(
    batch_size=st.integers(min_value=1, max_value=20),
    num_classes=st.integers(min_value=2, max_value=10),
)
@settings(max_examples=30, deadline=None)
def test_accuracy_boundedness_property(batch_size: int, num_classes: int) -> None:
    """Property test: Accuracy must always fall within [0.0, 1.0]."""
    pred = torch.randn(batch_size, num_classes)
    label = torch.randint(0, num_classes, (batch_size,))
    acc = accuracy(pred, label)
    assert 0.0 <= acc <= 1.0


@pytest.mark.property
@given(
    batch_size=st.integers(min_value=1, max_value=15),
    num_classes=st.integers(min_value=2, max_value=8),
    shift=st.floats(
        min_value=-1000.0, max_value=1000.0, allow_nan=False, allow_infinity=False
    ),
)
@settings(max_examples=25, deadline=None)
def test_accuracy_shift_invariance_property(
    batch_size: int, num_classes: int, shift: float
) -> None:
    """Property test: Adding a constant scalar to logits does not change accuracy."""
    pred = torch.randn(batch_size, num_classes)
    label = torch.randint(0, num_classes, (batch_size,))

    acc_orig = accuracy(pred, label)
    acc_shifted = accuracy(pred + shift, label)

    assert np.isclose(acc_orig, acc_shifted)


@pytest.mark.property
@given(
    batch_size=st.integers(min_value=1, max_value=20),
    num_classes=st.integers(min_value=2, max_value=10),
)
@settings(max_examples=25, deadline=None)
def test_accuracy_constructed_perfect_match(batch_size: int, num_classes: int) -> None:
    """Property test: If the true class logit is dominant for every sample, accuracy is 1.0."""
    label = torch.randint(0, num_classes, (batch_size,))
    pred = torch.zeros(batch_size, num_classes)
    for i in range(batch_size):
        pred[i, label[i]] = 100.0

    acc = accuracy(pred, label)
    assert acc == pytest.approx(1.0)


@pytest.mark.property
@given(
    batch_size=st.integers(min_value=1, max_value=20),
    num_classes=st.integers(min_value=2, max_value=10),
)
@settings(max_examples=25, deadline=None)
def test_accuracy_constructed_zero_match(batch_size: int, num_classes: int) -> None:
    """Property test: If an incorrect class logit is dominant for every sample, accuracy is 0.0."""
    label = torch.randint(0, num_classes, (batch_size,))
    pred = torch.zeros(batch_size, num_classes)
    for i in range(batch_size):
        wrong_class = (int(label[i]) + 1) % num_classes
        pred[i, wrong_class] = 100.0

    acc = accuracy(pred, label)
    assert acc == pytest.approx(0.0)
