import hypothesis.strategies as st
import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings

from mlops.models import ConvBlock, Neural_Numbers


@pytest.mark.unit
def test_neural_numbers_initialization() -> None:
    """Test model structure and sub-modules for CNN architecture."""
    model = Neural_Numbers()
    assert isinstance(model.conv1, ConvBlock)
    assert isinstance(model.conv2, ConvBlock)
    assert isinstance(model.flatten, nn.Flatten)
    assert hasattr(model, "block")
    assert isinstance(model.classifier, nn.Linear)
    assert model.classifier.out_features == 10
    assert isinstance(model.model, nn.Sequential)


@pytest.mark.unit
def test_neural_numbers_custom_dimensions() -> None:
    """Test CNN initialization with custom channels, hidden dimensions, and classes."""
    model = Neural_Numbers(
        in_channels=3,
        hidden_dim=64,
        num_classes=5,
        conv_channels=(8, 16),
    )
    assert model.classifier.out_features == 5
    x = torch.randn(4, 3, 28, 28)
    out = model(x)
    assert out.shape == (4, 5)


@pytest.mark.unit
def test_neural_numbers_forward_image_tensor() -> None:
    """Test forward pass with 4D image tensors (B, 1, 28, 28)."""
    model = Neural_Numbers()
    x = torch.randn(8, 1, 28, 28)
    out = model(x)
    assert out.shape == (8, 10)


@pytest.mark.unit
def test_neural_numbers_forward_flattened_tensor() -> None:
    """Test forward pass with 2D pre-flattened tensors (B, 784)."""
    model = Neural_Numbers()
    x = torch.randn(4, 784)
    out = model(x)
    assert out.shape == (4, 10)


@pytest.mark.unit
def test_neural_numbers_eval_mode_deterministic() -> None:
    """Test that model in eval mode produces identical outputs for the same input."""
    model = Neural_Numbers()
    model.eval()
    x = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert torch.allclose(out1, out2)


@pytest.mark.property
@given(batch_size=st.integers(min_value=1, max_value=16))
@settings(max_examples=20, deadline=None)
def test_neural_numbers_batch_size_property(batch_size: int) -> None:
    """Property test: Model outputs (batch_size, 10) and finite logits for any batch size."""
    model = Neural_Numbers()
    x = torch.randn(batch_size, 1, 28, 28)
    out = model(x)

    assert out.shape == (batch_size, 10)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


@pytest.mark.integration
def test_neural_numbers_gradient_propagation() -> None:
    """Integration test: Verify forward pass, loss calculation, and backward pass populate parameter gradients."""
    model = Neural_Numbers()
    criterion = nn.CrossEntropyLoss()
    x = torch.randn(4, 1, 28, 28)
    target = torch.tensor([0, 1, 2, 3])

    pred = model(x)
    loss = criterion(pred, target)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Parameter {name} has no gradient"
        assert not torch.isnan(param.grad).any(), (
            f"Parameter {name} gradient contains NaN"
        )
