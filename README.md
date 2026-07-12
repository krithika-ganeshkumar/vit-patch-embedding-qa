# Reliability‑First Patch Embedding (PyTorch)

A production‑quality implementation of **Patch Embedding**, the first reliability‑critical stage of a Vision Transformer (ViT). This repository focuses on **ML Systems QA**, ensuring that patch extraction is predictable, testable, and safe across input sizes and training conditions.

## What this repo provides

- Clean, readable PyTorch `PatchEmbedding` implementation
- Reliability checks: shape invariants, defensive validation, explicit assumptions
- QA-focused test suite: shapes, failure modes, invariants
- Full engineering write‑up in `docs/patch_embedding_qa_blog.md`
- Companion [Medium article](https://medium.com/@krithikaganeshkumar/reliability-first-patch-embedding-designing-and-testing-the-foundation-of-a-vision-transformer-565202a88fc4)



<p align="left">

  <!-- Python version -->
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" />

  <!-- PyTorch version -->
  <img src="https://img.shields.io/badge/PyTorch-2.x-red.svg" />

  <!-- License -->
  <img src="https://img.shields.io/badge/License-MIT-green.svg" />

  <!-- Tests -->
  <img src="https://img.shields.io/badge/Tests-PyTest%20✔-brightgreen.svg" />

  <!-- Last commit -->
  <img src="https://img.shields.io/github/last-commit/krithika-ganeshkumar/vit-patch-embedding-qa.svg" />

  <!-- Repo size -->
  <img src="https://img.shields.io/github/repo-size/krithika-ganeshkumar/vit-patch-embedding-qa.svg" />

</p>

<p align="left">
  <!-- badges -->
</p>

## 🧭 Module Roadmap

- Reliability-first PatchEmbedding implementation
- QA test suite for shapes, invariants, and failure modes
- Engineering write-up in `docs/patch_embedding_qa_blog.md`
- External documentation write-up 


## 🔒 Reliability Checklist (QA-Driven)

- Input shape validation (H, W divisible by patch size)
- Defensive checks for non-contiguous tensors
- Deterministic patch extraction across devices
- Explicit shape invariants for batch, channels, patches
- Clear failure modes with actionable error messages
- Unit tests for patch count, flattening, and embedding dim
- Tests for odd-sized images and invalid patch sizes
- No silent truncation or implicit assumptions


## Vision Transformer (ViT) — Patch Embedding with QA Checks
This repository implements the PatchEmbedding module for a Vision Transformer (ViT) with a strong focus on reliability, shape correctness, and QA-driven engineering.

Patch embedding is the first step in the ViT pipeline. It converts an image into a sequence of patch embeddings that can be fed into a Transformer encoder.

## Features

- Extracts non-overlapping patches using Conv2d
- Projects each patch into a vector of size `embed_dim`
- Outputs shape `(batch_size, num_patches, embed_dim)`
- Includes QA checks:
  - Image size must be divisible by patch size
  - Input height/width must match expected `img_size`
- Clean, PEP8-aligned implementation
- Example script included


## Files

- **patch_embedding.py**  
  PatchEmbedding module with QA checks and detailed comments.

- **example.py**  
  Runs a fake image through PatchEmbedding and prints the output shape.


## How to run

Install PyTorch:

pip install torch torchvision torchaudio

Run the example script:

python example.py

Expected output:

Output shape: torch.Size([1, 196, 768])

This corresponds to:

- Image size: 224×224
- Patch size: 16×16
- Number of patches: (224/16)² = 196
- Embedding dimension: 768

## Tests

This repository includes a QA-focused test suite under the `tests/` directory.

The tests are grouped into three categories:

- **test_shapes.py** — verifies output shapes, batch support, and patch count correctness  
- **test_failure_modes.py** — verifies safe and predictable error handling for invalid inputs  
- **test_invariants.py** — verifies training-safety properties such as gradient flow, determinism, and device consistency  

Run all tests with:

python -m pytest -q

## PatchEmbedding Output Shape

**Input image shape:**

(B, C, H, W)


**Output shape:**

(B, num_patches, embed_dim)

**Where:**

num_patches = (H / patch_size) * (W / patch_size)