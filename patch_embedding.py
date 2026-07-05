import torch 
import torch.nn as nn


# Define a class that represents the patch embedding module
class PatchEmbedding(nn.Module):
    # Default values follow ViT-Base conventions:
    # in_channels=3 for RGB
    # embed_dim=768 for standard ViT embedding size
    # These defaults make the module easy to use and reduce configuration errors,
    # and match common Vision Transformer implementations.
    def __init__(self, img_size, patch_size, in_channels=3, embed_dim=768):
        # Initialize the parent nn.Module class
        super().__init__()

        # Save parameters 
        self.img_size = img_size
        self.patch_size = patch_size
        
        # Compute how  many patches the image will produce
        # Example: 224x224 image with 16x16 patches -> (224/16)^2 = 196 patches
        self.num_patches = (img_size // patch_size) ** 2

        # Conv2d is used to:
        # 1. Extract patches (kernel_size = patch_size)
        # 2. Move across the image in non-overlapping steps (stride = patch_size)
        # 3. Project each patch into a vector of size embed_dim
        self.proj = nn.Conv2d(
            in_channels,             # Number of input channels (3 for RGB)
            embed_dim,               # Output dimension for each patch
            kernel_size=patch_size,  # Patch size
            stride=patch_size        # Move by patch_size each step -> non-overlapping patches
        )

    # Define what happens when data is passed through the module
    def forward(self, x):
        # Extract batch size, channels, height, width
        B, C, H, W = x.shape

        # QA CHECK: Ensure image size is divisible by patch size
        # Otherwise patch extraction would break or produce uneven patches
        if self.img_size % self.patch_size != 0:
            raise ValueError("Image size must be divisible by patch size.")
        
        # QA CHECK: Ensure input image matches expected size
        # This prevents silent failures and shape mismatches.
        if H != self.img_size or W != self.img_size:
            raise ValueError(f"Expected image size ({self.img_size}, {self.img_size}), "
                             f"but got ({H}, {W})")

        # Apply the Conv2d projection
        # This extracts patches and projects them into embed_dim
        # Output shape becomes:
        # (B, embed_dim, H/patch_size, W/patch_size)
        # Example: (1, 768, 14,14)
        x = self.proj(x)

        # Flatten the last two dimensions (patch grid)
        # (B, embed_dim, 14,14) -> (B, embed_dim, 196)
        x = x.flatten(2)

        # Transpose to match Transformer input format
        # (B, embed_dim, 196) -> (B, 196, embed_dim)
        x = x.transpose(1,2)

        # Final output: (B, num_patches, embed_dim)
        return x

