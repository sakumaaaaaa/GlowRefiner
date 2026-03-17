# GlowRefiner

**Glow-aware Refinement Network for Nighttime Image Dehazing**

NTIRE 2026 Nighttime Image Dehazing Challenge @ CVPR 2026 - **8th Place** (PSNR 26.018)

## Overview

GlowRefiner is a lightweight post-processing module that refines dehazed nighttime images by explicitly modeling residual glow artifacts. It can be plugged into any existing dehazing pipeline.

## Key Innovations

1. **Glow Detection Branch** - Explicitly detects and models residual glow regions
2. **Adaptive Refinement** - Learnable refinement strength to avoid over-processing
3. **Color Correction** - Compensates nighttime color shift caused by artificial lighting
4. **Detail Preservation** - Maintains high-frequency textures during refinement

## Architecture

```
Input → Encoder → Glow Detection → Decoder → Adaptive Fusion → Output
           ↓           ↓              ↓
       3-level    Channel +      Skip Connection
       features   Spatial Map    + Color Adjust
```

## Requirements

```bash
pip install torch torchvision numpy pillow tqdm
```

## Quick Start

### Download Pretrained Weights

The pretrained GlowRefiner model is included in `checkpoints/glow_refiner.pth`.

For Restormer backbone, download the deraining pretrained weights from the [official repository](https://github.com/swz30/Restormer).

### Inference

```bash
python inference.py \
    --input path/to/dehazed_images \
    --output path/to/refined_results \
    --checkpoint checkpoints/glow_refiner.pth \
    --tta  # Enable 4x TTA
```

### Training

```bash
python train.py \
    --dehazed_dir path/to/backbone_outputs \
    --gt_dir path/to/ground_truth \
    --checkpoint_dir checkpoints \
    --epochs 80 \
    --batch_size 4
```

## Full Pipeline (NTIRE 2026)

Our complete solution:

1. **Backbone**: Restormer (pretrained on deraining) with 8x TTA
2. **Post-processing**: Light guided filter + CLAHE
3. **Refinement**: GlowRefiner with 4x TTA

```bash
# Step 1: Backbone inference (requires Restormer)
python inference_backbone.py --input hazy_images --output dehazed

# Step 2: GlowRefiner refinement
python inference.py --input dehazed --output refined --tta
```

## Results

| Method | PSNR (dB) | SSIM |
|--------|-----------|------|
| Restormer (backbone) | 24.03 | 0.891 |
| + Light Post-process | 24.21 | 0.895 |
| + GlowRefiner | **26.018** | **0.912** |

## Citation

```bibtex
@inproceedings{glowrefiner2026,
  title={GlowRefiner: Glow-aware Refinement Network for Nighttime Image Dehazing},
  author={Li, Xiaotian},
  booktitle={CVPR Workshop on New Trends in Image Restoration and Enhancement},
  year={2026}
}
```

## License

MIT License

## Acknowledgments

- NTIRE 2026 Challenge Organizers
- Restormer: Efficient Transformer for High-Resolution Image Restoration (CVPR 2022)
