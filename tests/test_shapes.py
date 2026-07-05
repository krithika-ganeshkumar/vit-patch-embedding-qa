"""
Tests for all shape-related behaviors of PatchEmbedding.

These tests verify:
- Correct output shape for a single image
- Correct output shape for batched input
- Correct patch count calculation based on image and patch size

Shape tests ensure the module produces the right tensor dimensions
for downstream Transformer layers.
"""


import torch
from patch_embedding import PatchEmbedding

def test_output_shape_single_batch():
    model = PatchEmbedding(224,16,3,768)
    x = torch.randn(1,3,224,224)
    out = model(x)
    num_patches = (224 // 16) ** 2
    assert out.shape == (1, num_patches, 768)

def test_output_shape_multi_batch():
    model = PatchEmbedding(224,16,3,768)
    x = torch.randn(8,3,224,224)
    out = model(x)
    num_patches = (224 // 16) ** 2
    assert out.shape == (8, num_patches, 768)

def test_patch_count_correctness():
    img_size = 256
    patch_size = 32
    embed_dim = 768

    model = PatchEmbedding(img_size, patch_size, 3, embed_dim)
    x = torch.randn(1, 3, img_size, img_size)
    out = model(x)

    expected_patches = (img_size // patch_size) ** 2
    assert out.shape[1] ==  expected_patches