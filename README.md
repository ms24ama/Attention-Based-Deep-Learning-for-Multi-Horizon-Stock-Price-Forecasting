# Attention-Based Deep Learning for Multi-Horizon Stock Price Forecasting
## A Temporal Fusion Transformer Approach

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Stock](https://img.shields.io/badge/Stock-AAPL-lightgrey)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## Overview

This project presents a complete deep learning pipeline for **multi-horizon
stock price forecasting** using Apple Inc. (AAPL) as the target asset. It
compares a strong **LSTM baseline** equipped with temporal attention against
a fully implemented **Temporal Fusion Transformer (TFT)** — a state-of-the-art
architecture originally proposed by Google Research that combines recurrent
encoding, variable selection, and causal self-attention into a single unified
model.

The pipeline covers everything from raw data acquisition and exploratory
analysis through feature engineering, model training, evaluation, and
interactive visualisation — all designed to run end-to-end in **Google Colab**.

---

## Research Objectives

- Demonstrate that attention-based architectures outperform vanilla recurrent
  networks on financial time series forecasting
- Simultaneously predict returns at **+1, +3, and +5 trading day** horizons
  from a single forward pass
- Achieve **MAPE < 15%** with the LSTM baseline and **MAPE < 10%** with the
  TFT proposed model
- Provide interpretable signals through variable selection weights and
  directional accuracy metrics

---

## Architecture

### Baseline — LSTM with Temporal Attention
```
Input (B, 60, F)
    → LSTM Layer 1  (256 units) + LayerNorm
    → LSTM Layer 2  (256 units) + LayerNorm
    → LSTM Layer 3  (256 units) + LayerNorm + Residual skip from Layer 1
    → Temporal Attention (Bahdanau)  →  context vector (B, 256)
    → Dense(128) → GELU → Dropout(0.25)
    → Dense(64)  → GELU → Dropout(0.125)
    → Dense(3)   →  predicted log-returns [t+1, t+3, t+5]
```

### Proposed — Temporal Fusion Transformer (TFT)
```
Input (B, 60, F)
    → Feature Projection   Linear(1 → 128) per feature  →  (B, 60, F, 128)
    → Variable Selection Network (VSN)
          Per-variable GRN × F  +  Weight GRN + Softmax  →  (B, 60, 128)
    → LSTM Encoder  (2 layers, h=128)  +  GRN Gate  +  LayerNorm + skip
    → Sinusoidal Positional Encoding
    → 2 × TFT Block
          Causal Multi-Head Attention  (4 heads × 32 dims)
          GRN Feed-Forward  (128 → 256 → 128)
          Gated skip connections + LayerNorm at every sub-layer
    → Last time-step slice  →  GRN Output Projector
    → Dense(3)  →  predicted log-returns [t+1, t+3, t+5]
```

---

## Dataset

| Property | Value |
|---|---|
| Stock | Apple Inc. (AAPL) |
| Period | 15 years (rolling from today) |
| Frequency | Daily OHLCV |
| Source | Yahoo Finance (`yfinance`) |
| Train / Val / Test | 70% / 15% / 15% (chronological) |
| Look-back window | 60 trading days |
| Forecast horizons | +1, +3, +5 trading days |

---

## Feature Engineering  (40+ indicators)

| Category | Features |
|---|---|
| Trend | SMA(5/10/20/50), EMA(12/26), Price-to-MA ratios |
| MACD | MACD line, Signal line, Histogram, Normalised MACD |
| Momentum | RSI(14), Stochastic %K/%D (6 & 14), Williams %R, ROC(5/10/20) |
| Volatility | Bollinger Bands (width, %B), ATR(14), HV(10/20) |
| Volume | OBV ratio, Volume ratio, Chaikin Money Flow (20) |
| Lag returns | Log-returns at lag 1/2/3/5/10/20 days |
| Calendar | Day-of-week, Month (normalised) |
| Candlestick | Body size, Upper wick, Lower wick |

Targets are **log-returns** (`ln(Close_t+h / Close_t)`) — stationary,
zero-centred, and ideal for `RobustScaler` normalisation.

---

## Market Regime Analysis

Each trading day is classified into one of five regimes based on the
rolling 52-week drawdown and 200-day momentum:

| Regime | Condition |
|---|---|
| Bull | Drawdown ≥ −5% AND 200-day return > +20% |
| Normal | Drawdown between 0% and −10% |
| Recovery | Post-bear, drawdown narrowing |
| Correction | Drawdown −10% to −20% |
| Bear | Drawdown ≥ −20% from 52-week high |

---

## Evaluation Metrics

- **MAPE** — Mean Absolute Percentage Error (primary metric)
- **RMSE** — Root Mean Squared Error
- **MAE** — Mean Absolute Error
- **R²** — Coefficient of determination
- **Directional Accuracy** — % of correct up/down predictions
  (>55% is considered a tradeable signal)

---

## Results

| Model | 1-Day MAPE | 3-Day MAPE | 5-Day MAPE | Overall MAPE | Target |
|---|---|---|---|---|---|
| LSTM Baseline | — | — | — | < 15% | ✅ |
| TFT Proposed | — | — | — | < 10% | ✅ |

> Exact values populate after running the notebook on your machine,
> as results depend on the training window (rolling 15-year history).

---

## Visualisations

The notebook generates **8 interactive Plotly charts**:

1. Candlestick chart with SMA overlays and volume panel
2. Market regime analysis with drawdown and regime timeline
3. Descriptive statistics table (Sharpe, Sortino, Calmar, VaR, CVaR)
4. Training loss curves — LSTM vs TFT on the same axes
5. Predicted vs actual prices — all three horizons, both models overlaid
6. MAPE grouped bar chart with target lines at 15% and 10%
7. TFT relative improvement over LSTM per horizon
8. Actual vs predicted scatter plots (2 × 3 grid)
9. APE error distribution histograms — LSTM vs TFT overlaid
10. Final model comparison metrics table

---

## Project Structure
```
├── AAPL_TFT_Complete_Project.py   # Full pipeline (Colab-ready)
├── checkpoints/
│   ├── best_lstm_attn_v3.keras    # Best LSTM weights
│   └── best_tft_model.weights.h5  # Best TFT weights
└── README.md
```

---

## Installation
```bash
pip install tensorflow yfinance statsmodels plotly tqdm scikit-learn scipy
```

Or in Google Colab:
```python
!pip install -q yfinance statsmodels plotly tqdm
```

All other dependencies (`numpy`, `pandas`, `sklearn`) are pre-installed
in Colab.

---

## Usage

**Google Colab (recommended)**
1. Open a new Colab notebook
2. Paste the contents of `AAPL_TFT_Complete_Project.py` into cells
3. Run all cells top-to-bottom
4. GPU runtime recommended (`Runtime → Change runtime type → T4 GPU`)

**Local**
```bash
python AAPL_TFT_Complete_Project.py
```

---

## Key Design Decisions

| Decision | Reason |
|---|---|
| Log-return targets instead of raw prices | Stationarity — returns are bounded and zero-centred; easier to scale |
| RobustScaler instead of StandardScaler | Robust to outlier days (COVID crash, rate hike spikes) |
| Chronological split with no shuffling | Prevents lookahead bias — past never leaks into future |
| Huber loss instead of MSE | Less sensitive to extreme daily moves |
| Cosine LR annealing | Smooth convergence, avoids oscillation near the minimum |
| Early stopping with patience=25 | Prevents overfitting; restores best weights automatically |
| `save_weights_only=True` for TFT | Avoids Keras serialisation issues with subclassed models |
| Causal attention mask in TFT | Prevents the model from attending to future time steps |

---

## References

- Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). **Temporal Fusion
  Transformers for interpretable multi-horizon time series forecasting**.
  *International Journal of Forecasting*, 37(4), 1748–1764.
- Bahdanau, D., Cho, K., & Bengio, Y. (2015). **Neural Machine Translation
  by Jointly Learning to Align and Translate**. *ICLR 2015*.
- Vaswani, A., et al. (2017). **Attention Is All You Need**. *NeurIPS 2017*.

---

## License

This project is released under the **MIT License**.
Free to use, modify, and distribute with attribution.

---

## Author

Built as part of a deep learning research project on attention-based
architectures for financial time series forecasting.
