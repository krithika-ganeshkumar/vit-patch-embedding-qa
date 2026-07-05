import torch
from patch_embedding import PatchEmbedding

# 1. Create a fake input image
# Shape: (batch_size, channels, height, width)
# Here: 1 image, 3 channels (RGB), 224x224 resolution

x = torch.randn(1, 3, 224, 224)

# 2. Create the patch embedding module
# Using ViT-Base defaults:
# img_size = 224
# patch_size = 16
# in_channels = 3
# embed_dim = 768

patch_embed = PatchEmbedding(
    img_size=224,
    patch_size=16,
    in_channels=3,
    embed_dim=768
)

# 3. Pass the fake image through the module
out = patch_embed(x)

# 4. Print the output shape
# Expected shape:
# (batch_size, num_patches, embed_dim)
# For 224x224 with 16x16 patches:
# num_patches = (224/16)^2 = 196
# So expected: (1, 196, 768)

print(f"Output shape: {out.shape}")