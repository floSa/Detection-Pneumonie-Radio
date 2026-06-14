# Dataset Information: Chest X-Ray Images (Pneumonia)

## Overview

This document provides instructions for obtaining and preparing the Kaggle Chest X-Ray Pneumonia dataset for training the pneumonia detection model.

## Dataset Details

| Property | Value |
|----------|-------|
| **Name** | Chest X-Ray Images (Pneumonia) |
| **Source** | Kaggle / Mendeley Data |
| **Classes** | 2 (Normal, Pneumonia) |
| **Total Images** | 5,856 |
| **Total Size** | ~1.16 GB |

### Split Distribution

| Split | Images | Size |
|-------|--------|------|
| Training | 5,216 | ~1.07 GB |
| Validation | 16 | ~42.8 MB |
| Testing | 624 | ~35.4 MB |


## Download Instructions

### Option 1: Direct Download (Kaggle)

1. Visit: https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia
2. Click "Download" (requires Kaggle account)
3. Extract the ZIP file

### Option 2: Mendeley Data (Original Source)

Download from: https://data.mendeley.com/datasets/rscbjbr9sj/2

## Project Structure & Setup

To ensure the training script works correctly, place the dataset in the `datas` folder at the root of the project:

```
image_detection_pneumonia/
├── datas/
│   └── chest_xray/         <-- Extracted dataset root
│       ├── train/
│       ├── val/
│       └── test/
├── train_pneumonia_pytorch.py
└── ...
```

## Usage with Model

The training process is fully automated in `train_pneumonia_pytorch.py`. It includes:
1. **Automatic Mean/Std Calculation**: Computes normalization statistics from the training set.
2. **Two-Phase Training**:
   - **Phase 1**: Trains only the classifier head (EfficientNet-B4 features frozen).
   - **Phase 2**: Fine-tunes the entire model with a lower learning rate.
3. **Mixed Precision (AMP)**: Uses standard torch AMP for optimization on RTX 30xx/40xx cards.
4. **Imbalanced Handling**: Calculates positive weights dynamically based on class distribution.

To start training:

```bash
# Ensure you are in the project root and environment is active
python train_pneumonia_pytorch.py
```

Outputs will be saved to:
- **Models**: `modèles/[DATE]_pneumonia_model_b4.pth`
- **Results**: `pneumonia_results/[DATE]/` (Plots & Reports)

## Data Augmentation

The pipeline uses `torchvision.transforms` with the following configurations (optimized for EfficientNet):

- **Resize**: 380x380 pixels
- **Rotation**: ±12 degrees
- **Color Jitter**:
  - Contrast: 0.2
  - Brightness: 0.1
- **Horizontal Flip**: Randomly applied
- **Normalization**: Standardized using calculated dataset mean and std
