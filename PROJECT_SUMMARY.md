# Swin Transformer Efficiency Improvements - Project Summary

## Overview

This project implements efficiency improvements for the Swin Transformer architecture, focusing on making the model more suitable for mobile and edge deployment. The work is based on the original Swin Transformer paper (Liu et al., 2021) and extends it with three main efficiency enhancements.

## Implemented Features

### 1. Lightweight Model Variants

Created two smaller variants of Swin Transformer:

- **Swin-Nano**: ~50-60% parameter reduction
  - Embed dim: 96 → 64
  - Depths: [2,2,6,2] → [2,2,4,2]
  - Heads: [3,6,12,24] → [2,4,8,16]
  - MLP ratio: 4.0 → 3.0

- **Swin-Pico**: ~75-80% parameter reduction
  - Embed dim: 96 → 48
  - Depths: [2,2,6,2] → [2,2,3,2]
  - Heads: [3,6,12,24] → [2,4,6,12]
  - MLP ratio: 4.0 → 2.5

**Files Created:**
- `configs/swin/swin_nano_*.yaml`
- `configs/swin/swin_pico_*.yaml`

### 2. Dynamic Window Sizing

Implemented multi-scale window ensemble approach:
- Runs Swin with different window sizes (4, 7, 14)
- Combines outputs using weighted averaging
- Captures both fine-grained and coarse-grained features

**Files Created:**
- `models/dynamic_window_swin.py`

### 3. Pruning Strategies

Implemented unstructured pruning utilities:
- Magnitude-based weight pruning
- Configurable pruning ratios
- Sparsity calculation
- Model size reduction analysis

**Files Created:**
- `utils/pruning.py`

### 4. CIFAR-10/100 Dataset Support

Extended the data loading pipeline to support CIFAR datasets:
- Automatic dataset download
- Proper image resizing (32x32 → 224x224)
- Training and validation splits

**Files Modified:**
- `data/build.py`

### 5. Efficiency Metrics

Comprehensive efficiency evaluation:
- Parameter counting
- FLOPs calculation
- Model size (MB)
- Inference time measurement
- Comparison utilities

**Files Created:**
- `utils/efficiency_metrics.py`
- `evaluate_efficiency.py`
- `compare_models.py`

## Project Structure

```
Swin-Transformer/
├── configs/swin/
│   ├── swin_tiny_cifar10.yaml          # Baseline
│   ├── swin_tiny_cifar100.yaml         # Baseline
│   ├── swin_nano_cifar10.yaml          # Lightweight variant
│   ├── swin_nano_cifar100.yaml         # Lightweight variant
│   ├── swin_pico_cifar10.yaml          # Ultra-lightweight
│   └── swin_pico_cifar100.yaml         # Ultra-lightweight
├── models/
│   └── dynamic_window_swin.py          # Dynamic windows
├── utils/
│   ├── pruning.py                      # Pruning utilities
│   └── efficiency_metrics.py          # Metrics calculation
├── data/
│   └── build.py                        # CIFAR support added
├── main.py                             # Training script
├── evaluate_efficiency.py              # Efficiency evaluation
├── compare_models.py                   # Model comparison
├── README_EFFICIENCY.md                # Detailed documentation
└── QUICKSTART.md                       # Quick start guide
```

## Usage Examples

### Training
```bash
# Train baseline
python main.py --cfg configs/swin/swin_tiny_cifar10.yaml --data-path ./data --local_rank 0

# Train lightweight variant
python main.py --cfg configs/swin/swin_nano_cifar10.yaml --data-path ./data --local_rank 0
```

### Evaluation
```bash
# Evaluate efficiency
python evaluate_efficiency.py --cfg configs/swin/swin_tiny_cifar10.yaml --data-path ./data

# Compare models
python compare_models.py \
    --configs configs/swin/swin_tiny_cifar10.yaml configs/swin/swin_nano_cifar10.yaml \
    --names swin_tiny swin_nano --data-path ./data
```

## Expected Results

### Parameter Reduction
- Swin-Tiny: ~28M parameters (baseline)
- Swin-Nano: ~12-15M parameters (50-60% reduction)
- Swin-Pico: ~6-8M parameters (75-80% reduction)

### Accuracy Trade-offs (CIFAR-10)
- Swin-Nano: <2-3% accuracy drop
- Swin-Pico: <3-5% accuracy drop

### FLOPs Reduction
- Nano: ~50-60% reduction
- Pico: ~70-80% reduction

## Key Contributions

1. **Systematic efficiency analysis** of Swin Transformer variants
2. **Practical implementation** ready for deployment
3. **Comprehensive evaluation tools** for efficiency metrics
4. **Clear documentation** for reproducibility

## Future Enhancements

Potential extensions:
1. Structured pruning (attention head removal)
2. Knowledge distillation from larger models
3. Quantization support (INT8, FP16)
4. Mobile deployment optimization (TensorRT, ONNX)

## Dependencies

- PyTorch >= 1.8.0
- torchvision
- timm
- fvcore
- yacs

## Citation

Original Swin Transformer:
```bibtex
@article{liu2021swin,
  title={Swin Transformer: Hierarchical Vision Transformer using Shifted Windows},
  author={Liu, Ze and Lin, Yutong and Cao, Yue and Hu, Han and Wei, Yixuan and Zhang, Zheng and Lin, Stephen and Guo, Baining},
  journal={arXiv preprint arXiv:2103.14030},
  year={2021}
}
```

## Notes

- All models train from scratch (no ImageNet pretraining) for fair comparison
- CIFAR images are resized to 224x224 to match Swin's expected input size
- Training hyperparameters are consistent across all variants
- Code is based on the official Microsoft Swin Transformer repository
