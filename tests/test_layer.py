import hypothesis.strategies as st
import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings

from mlops.models import ConvBlock, DenseBlock


@pytest.mark.unit
def test_dense_block_initialization() -> None:
    """Test that DenseBlock initializes with expected sub-layers."""
    block = DenseBlock(in_features=784, out_features=128)
    assert isinstance(block.linear, nn.Linear)
    assert isinstance(block.relu, nn.ReLU)
    assert block.linear.in_features == 784
    assert block.linear.out_features == 128


@pytest.mark.unit
def test_dense_block_forward_shape() -> None:
    """Test forward pass of DenseBlock produces tensor of correct shape."""
    block = DenseBlock(in_features=784, out_features=128)
    x = torch.randn(8, 784)
    out = block(x)

    assert isinstance(out, torch.Tensor)
    assert out.shape == (8, 128)


@pytest.mark.unit
def test_dense_block_activation_non_negative() -> None:
    """Test that ReLU activation ensures all output elements are non-negative."""
    block = DenseBlock(in_features=10, out_features=5)
    x = torch.randn(16, 10)
    out = block(x)

    assert torch.all(out >= 0.0).item() is True


@pytest.mark.unit
def test_dense_block_backward_gradients() -> None:
    """Test that gradients flow backwards through DenseBlock parameters."""
    block = DenseBlock(in_features=20, out_features=10)
    x = torch.randn(4, 20)
    out = block(x)
    loss = out.sum()
    loss.backward()

    assert block.linear.weight.grad is not None
    assert block.linear.bias.grad is not None
    assert not torch.isnan(block.linear.weight.grad).any()
    assert not torch.isnan(block.linear.bias.grad).any()


@pytest.mark.property
@given(
    batch_size=st.integers(min_value=1, max_value=32),
    in_features=st.integers(min_value=2, max_value=64),
    out_features=st.integers(min_value=1, max_value=32),
)
@settings(max_examples=25, deadline=None)
def test_dense_block_properties(
    batch_size: int, in_features: int, out_features: int
) -> None:
    """Property test: DenseBlock outputs expected shape and non-negative values for arbitrary dimensions."""
    block = DenseBlock(in_features=in_features, out_features=out_features)
    x = torch.randn(batch_size, in_features)
    out = block(x)

    assert out.shape == (batch_size, out_features)
    assert torch.all(out >= 0.0).item() is True
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


@pytest.mark.unit
def test_conv_block_initialization() -> None:
    """Test that ConvBlock initializes with expected sub-layers."""
    block = ConvBlock(in_channels=1, out_channels=16)
    assert isinstance(block.conv, nn.Conv2d)
    assert isinstance(block.relu, nn.ReLU)
    assert isinstance(block.pool, nn.MaxPool2d)
    assert block.conv.in_channels == 1
    assert block.conv.out_channels == 16


@pytest.mark.unit
def test_conv_block_forward_shape() -> None:
    """Test forward pass of ConvBlock produces tensor of correct pooled shape."""
    block = ConvBlock(in_channels=1, out_channels=16, pool=True)
    x = torch.randn(4, 1, 28, 28)
    out = block(x)

    assert isinstance(out, torch.Tensor)
    assert out.shape == (4, 16, 14, 14)


@pytest.mark.unit
def test_conv_block_backward_gradients() -> None:
    """Test that gradients flow backwards through ConvBlock parameters."""
    block = ConvBlock(in_channels=3, out_channels=8)
    x = torch.randn(2, 3, 16, 16)
    out = block(x)
    loss = out.sum()
    loss.backward()

    assert block.conv.weight.grad is not None
    assert block.conv.bias is not None
    assert block.conv.bias.grad is not None
    assert not torch.isnan(block.conv.weight.grad).any()
    assert not torch.isnan(block.conv.bias.grad).any()
