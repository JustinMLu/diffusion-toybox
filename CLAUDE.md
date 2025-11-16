# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This is **minDiffusion (diffusion-toybox)**, an educational implementation of Denoising Diffusion Probabilistic Models (DDPM) with a focus on simplicity and clarity. The codebase provides progressively complex examples from a minimal 200-line implementation to full dataset training.

## Key Commands

### Training Models
```bash
# Minimal self-contained DDPM on MNIST (~200 lines)
python superminddpm.py

# CIFAR10 with modular components
python train_cifar10.py

# CelebA face generation (requires kagglehub)
python train_celeba.py
```

### Hardware Configuration
- Scripts default to different CUDA devices (`cuda:0` or `cuda:1`)
- Modify device in script if needed: `device = "cuda:0"`
- Training typically takes 1-3 hours on RTX 3090

## Architecture Overview

### Core Components

1. **mindiffusion/ddpm.py**: Main DDPM implementation
   - `DDPM` class: Forward diffusion process and reverse sampling
   - `ddpm_schedules()`: Pre-computes noise schedules (alpha/beta parameters)
   - Training: Predicts noise added to images at random timesteps
   - Sampling: Iteratively denoises from pure noise to generate images

2. **mindiffusion/ddim.py**: DDIM (faster sampling variant)
   - Extends DDPM with deterministic/stochastic sampling
   - Same training, but samples in 50-100 steps vs 1000

3. **mindiffusion/unet.py**: U-Net architecture for noise prediction
   - `NaiveUnet`: 3-level encoder-decoder with skip connections
   - `TimeSiren`: Sinusoidal time embeddings
   - Uses GroupNorm throughout for stability

### Training Flow
```
Dataset → Add noise at timestep t → Predict noise with U-Net → MSE loss → Backprop
```

### Sampling Flow
```
Pure noise x_T → Iteratively denoise (T to 1) → Generated image x_0
```

## Important Implementation Details

- **Noise Schedule**: Linear beta schedule from 1e-4 to 0.02 over 1000 timesteps
- **Time Embeddings**: Sinusoidal positional embeddings expanded via MLP
- **Loss Function**: MSE between predicted and actual noise
- **Checkpoints**: Saved as `ddpm_{dataset}.pth`
- **Sample Images**: Generated each epoch to `contents/ddpm_sample_{dataset}{epoch}.png`

## Dataset-Specific Notes

- **MNIST** (`superminddpm.py`): 28x28 grayscale, batch_size=128, lr=2e-4
- **CIFAR10** (`train_cifar10.py`): 32x32 RGB, batch_size=512, lr=1e-5, feature_dim=128
- **CelebA** (`train_celeba.py`): 128x128 RGB faces, batch_size=32, lr=2e-5
  - Uses kagglehub for automatic dataset download
  - Expects ImageFolder structure

## Mathematical Notation

The code follows standard DDPM paper notation:
- `x_0`: Original data
- `x_t`: Noisy data at timestep t
- `eps`: Gaussian noise
- `alpha_t`, `beta_t`: Noise schedule parameters
- `alphabar_t`: Cumulative product of alphas

## Development Tips

- Start with `superminddpm.py` to understand core concepts
- Use modular components in `mindiffusion/` for experiments
- Monitor generated samples in `contents/` directory during training
- Adjust batch size based on GPU memory
- For faster iteration, reduce number of epochs or use DDIM sampling

## Current Branch Structure

- Main branch: `master`
- Feature branches for specific improvements (e.g., `1-setup-repo-and-add-explanatory-comments`)

## Dependencies

Required packages (install latest versions):
- `torch`
- `torchvision`
- `tqdm`
- `kagglehub` (only for train_celeba.py)