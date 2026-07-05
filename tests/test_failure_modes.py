"""
Tests for all failure-mode behaviors of PatchEmbedding.

These tests verify that the module raises clear, intentional errors when:
- Image size does not match expected dimensions
- Image size is not divisible by patch size
- Input channels do not match the configured in_channels

Failure-mode tests ensure the module fails safely and predictably
when given invalid input.
"""

import torch
import pytest 
from patch_embedding import PatchEmbedding

def test_invalid_image_size():
    model = PatchEmbedding(224, 16, 3, 768)
    x = torch.randn(1, 3, 200, 224)
    with pytest.raises(ValueError):
        model(x)

def test_patch_size_not_divisible():
    model = PatchEmbedding(230, 16, 3, 768)
    x = torch.randn(1, 3, 230, 230)
    with pytest.raises(ValueError):
        model(x)

def test_channel_mismatch():
    model = PatchEmbedding(224, 16, 3, 768)
    x = torch.randn(1, 1, 224, 224)
    with pytest.raises(RuntimeError):
        model(x)