# Kaggle Weather Transformer

<div align="center">

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-11.6-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Transformer-based weather forecasting on the Kaggle Weather Dataset —  
with Sparse Local Attention, CNN joint-training, and comprehensive ablation studies.**

</div>

---

## Highlights

| Innovation | Detail |
|-----------|--------|
| **Sparse Local Attention** | O(n·w) complexity via a 24-hour sliding window, aligned with diurnal cycles. Reduces redundant global attention in purely temporal data. |
| **CNN-Transformer Hybrid** | 1-D CNN front-end extracts local temporal patterns; Transformer focuses on long-range global context. Division-of-labor yields the best accuracy. |
| **Dual Dropout Regularisation** | Dropout inserted *before and after* each projection layer, combating severe overfitting on the small Kaggle dataset (≈96k samples). |
| **Full ablation study** | Five architectures compared — Base Transformer, Enhanced Transformer (sparse), CNN+Sparse Transformer, CNN+Full Transformer, LSTM — under identical data/evaluation protocols. |

**Best result: CNN-Transformer (full attention) — Test RMSE 3.17 °C on 24-hour temperature forecasting.**

---

## Architecture Overview

```
Input (batch, 72, 6)
        │
┌───────▼───────┐          ┌─────────────────────────────┐
│  CNN Front-End │          │  Transformer Encoder Stack   │
│  Conv1d k=3   │──proj──▶│  Multi-Head Attention  ×3    │
│  GELU         │          │  + Residual + LayerNorm      │
└───────────────┘          │  + GELU FFN                  │
        │                  └──────────────┬────────────────┘
        └──── PositionalEncoding ─────────┘
                                          │
                               Linear(d_model → 24)
                                          │
                              Output (batch, 24)  ← 24-hour temperature forecast
```

### Model Variants

```
Base Transformer          →  Simple encoder, no positional encoding (ablation baseline)
Enhanced Transformer      →  + Sine-cosine PE + Sparse Local Attention (w=24)
CNN-Transformer (Sparse)  →  CNN front-end + Sparse Attention Transformer
CNN-Transformer (Full)    →  CNN front-end + Full Attention Transformer  ★ Best
LSTM Baseline             →  2-layer stacked LSTM, hidden=128
```

---

## Results

### Quantitative Comparison

| Model | Val Loss (MSE) | Test RMSE (°C) |
|-------|:--------------:|:--------------:|
| Base Transformer (no PE) | ~0.18 | — |
| Enhanced Transformer (sparse attn) | ~0.15 | — |
| CNN-Transformer (sparse attn) | 0.13 | ~3.60 |
| **CNN-Transformer (full attn)** | **0.11** | **3.17** |
| LSTM Baseline | ~0.14 | ~3.50 |

> Task: predict next-24h temperature from 72h of 6 meteorological features.  
> Evaluation metric: Root Mean Squared Error (°C).

### Key Findings

1. **Positional encoding is critical.** Removing it (Base Transformer) increases loss by ~20%, confirming that explicit temporal ordering is essential for weather data.

2. **CNN local features > Sparse attention.** When the CNN already handles local temporal patterns, full attention in the Transformer outperforms sparse attention (0.11 vs 0.13), because the Transformer can then focus exclusively on long-range dependencies.

3. **LSTM is competitive but limited.** Strong for short-range patterns, but slower to train due to sequential processing and struggles with dependencies > 24 hours.

4. **Sparse attention is still useful in isolation.** Without the CNN, sparse attention significantly reduces overfitting compared to full attention in a pure Transformer.

---

## Project Structure

```
Kaggle-Weather-Transformer/
├── 完整.ipynb              # Full experimental notebook (all models, training curves, visualisations)
├── train.py                # CLI training script (all 5 models)
├── evaluate.py             # Checkpoint evaluation + error analysis plots
│
├── models/
│   ├── __init__.py
│   ├── base_transformer.py     # Baseline Transformer (no PE)
│   ├── sparse_transformer.py   # SparseLocalAttention + PositionalEncoding
│   ├── cnn_transformer.py      # CNN-Transformer (sparse & full attention variants)
│   └── lstm.py                 # LSTM baseline
│
├── data/
│   ├── __init__.py
│   └── dataset.py          # Data loading, preprocessing, WeatherDataset class
│
├── configs/
│   └── default.yaml        # Default hyperparameters
│
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the Dataset

Download [`weatherHistory.csv`](https://www.kaggle.com/datasets/muthuj7/weather-dataset) from Kaggle and place it anywhere accessible.

### 3. Train

```bash
# Best model (CNN-Transformer, full attention)
python train.py --model cnn_transformer --data /path/to/weatherHistory.csv

# LSTM baseline
python train.py --model lstm --data /path/to/weatherHistory.csv

# Ablation: enhanced Transformer with sparse attention
python train.py --model sparse_transformer --data /path/to/weatherHistory.csv
```

Training automatically applies:
- **AdamW** optimiser with L2 weight decay
- **ReduceLROnPlateau** scheduler (factor=0.5, patience=3)
- **Gradient clipping** (max norm 0.5)
- **Early stopping** (default patience=4)
- Best checkpoint saved to `checkpoints/best_<model>.pth`

### 4. Evaluate

```bash
python evaluate.py \
  --model cnn_transformer \
  --ckpt checkpoints/best_cnn_transformer.pth \
  --data /path/to/weatherHistory.csv
```

Outputs:
- Test RMSE and MAE in °C
- `outputs/<model>_forecast.png` — 100-step prediction overlay
- `outputs/<model>_error_dist.png` — absolute error histogram

### 5. Run the Full Notebook

Open `完整.ipynb` in Jupyter Lab/Notebook to reproduce all experiments, training curves, and prediction visualisations interactively.

---

## Dataset

**Kaggle Weather Dataset** ([link](https://www.kaggle.com/datasets/muthuj7/weather-dataset))

- Hourly meteorological records from a single station over ~10 years
- **Features used (6):** Temperature (°C), Humidity, Wind Speed (km/h), Wind Bearing (degrees), Visibility (km), Pressure (millibars)
- **Task:** Given 72 hours of history, predict the next 24 hours of temperature
- Preprocessing: forward/backward fill → StandardScaler normalisation

---

## Sparse Local Attention

The standard self-attention scales as $O(n^2)$ in both time and memory. Our **Sparse Local Attention** restricts each query to a window of $w$ neighbouring keys:

$$\text{SparseAttention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top + M}{\sqrt{d_k}}\right)V$$

where $M_{ij} = 0$ if $|i-j| \le w/2$ else $-\infty$, reducing effective complexity to $O(n \cdot w)$.

With $w = 24$ (one day), the model captures diurnal patterns explicitly while ignoring distant irrelevant time steps — a natural inductive bias for weather data.

---

## Environment

| Component | Version |
|-----------|---------|
| Python | 3.8+ |
| PyTorch | 2.0+ |
| CUDA Toolkit | 11.6 |
| cuDNN | 8.2 |
| GPU (reference) | NVIDIA RTX 3070 |

---

## Citation

If you find this work useful, please cite:

```bibtex
@misc{chen2024weathertransformer,
  title  = {The Performance of Transformer on the Kaggle Weather Dataset},
  author = {Chen, Qi and Xu, Haozhe},
  year   = {2024},
  note   = {Course project. \url{https://github.com/Finvoler/Kaggle-Weather-Transformer}}
}
```

---

## References

1. Vaswani et al. (2017). *Attention Is All You Need.* arXiv:1706.03762  
2. Hochreiter & Schmidhuber (1997). *Long Short-Term Memory.* Neural Computation.  
3. LeCun et al. (1998). *Gradient-based learning applied to document recognition.* Proc. IEEE.  
4. Box & Jenkins (1970). *Time Series Analysis: Forecasting and Control.*  
5. Beltagy et al. (2020). *Longformer: The Long-Document Transformer.* arXiv:2004.05150  
6. Liu et al. (2023). *Learned Image Compression With Mixed Transformer-CNN Architectures.* CVPR.  

---

## License

This project is released under the [MIT License](LICENSE).
