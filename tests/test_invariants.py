"""
Tests for training-safety invariants of PatchEmbedding.

These invariants must always hold:
- Gradient flow: autograd must propagate gradients through the module
- Deterministic output: same input must produce identical output
- Device consistency: module must behave correctly on GPU when available

Invariant tests ensure the module is reliable inside training pipelines.
"""

import torch
from patch_embedding import PatchEmbedding

def test_gradient_flow():
    model = PatchEmbedding(224, 16, 3, 768)
    x = torch.randn(2, 3, 224, 224, requires_grad=True)
    out = model(x)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert torch.all(x.grad != 0)

def test_deterministic_output():
    model = PatchEmbedding(224, 16, 3, 768)
    x = torch.randn(1, 3, 224, 224)
    out1 = model(x)
    out2 = model(x)
    assert torch.allclose(out1, out2)

def test_gpu_consistency():
    if not torch.cuda.is_available():
        return
    model = PatchEmbedding(224, 16, 3, 768).cuda()
    x = torch.randn(1, 3, 224, 224).cuda()
    out = model(x)
    assert out.is_cuda
