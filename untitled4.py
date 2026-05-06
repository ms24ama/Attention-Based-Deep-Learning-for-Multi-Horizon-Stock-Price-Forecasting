# -*- coding: utf-8 -*-


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  Attention-Based Deep Learning for Multi-Horizon Stock Price             ║
# ║  Forecasting: A Temporal Fusion Transformer Approach                     ║
# ║                                                                          ║
# ║  Stock   : AAPL (Apple Inc.)                                             ║
# ║  Targets : Log-returns at +1, +3, +5 trading days                        ║
# ║  Baseline: LSTM + Temporal Attention                                     ║
# ║  Proposed: Temporal Fusion Transformer (TFT)                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# ── Cell 1: Install & Import ─────────────────────────────────────────────────
!pip install -q yfinance statsmodels plotly tqdm

import os, warnings, math, copy, time
import yfinance as yf
import pandas as pd
import numpy as np
from tqdm import tqdm
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from scipy import stats as sp_stats
from statsmodels.tsa.stattools import adfuller
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, LayerNormalization,
    Add, Layer, MultiHeadAttention, ELU, Activation,
    GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau,
                                        ModelCheckpoint, LearningRateScheduler)
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K

warnings.filterwarnings('ignore')

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Constants ────────────────────────────────────────────────────────────────
TICKER       = "AAPL"
TICKER_NAME  = "Apple Inc."
SEQ_LEN      = 60
BATCH_SIZE   = 32
EPOCHS       = 150
TARGET_COLS  = ["Target_1", "Target_3", "Target_5"]
HORIZONS     = [1, 3, 5]

CHECKPOINT_DIR  = "/content/checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
CHECKPOINT_LSTM = os.path.join(CHECKPOINT_DIR, "best_lstm_attn_v3.keras")
CHECKPOINT_TFT  = os.path.join(CHECKPOINT_DIR, "best_tft_model.keras")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  1. DATA DOWNLOAD                                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝
end_date   = datetime.now()
start_date = end_date - timedelta(days=15 * 365)

df = yf.download(TICKER, start=start_date, end=end_date, auto_adjust=True)

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df = df[["Open", "High", "Low", "Close", "Volume"]]
for col in ["Open", "High", "Low", "Close"]:
    df[col] = df[col].astype(float)
df["Volume"] = df["Volume"].astype(int)
df.dropna(inplace=True)

print(f"✅ {TICKER}: {df.shape[0]} rows | "
      f"{df.index[0].date()} → {df.index[-1].date()}")
print(df.head())

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PLOTTING HELPERS                                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def hex_to_rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

LABEL      = "#E2E5ED"
BEAR_COLOR = "#FF4D6A"
TEAL       = "#00DC82"
BRIGHT     = "#F3F4F6"
MUTED      = "#7D8499"
CHART_FONT = "Courier New"
BG_PAPER   = "#06080C"

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CANDLESTICK + VOLUME CHART                                              ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def plot_stock(input_df, ticker, name, color_up, color_down="#FF4D6A"):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.72, 0.28], vertical_spacing=0.04)

    fig.add_trace(go.Candlestick(
        x=input_df.index,
        open=input_df["Open"], high=input_df["High"],
        low=input_df["Low"],   close=input_df["Close"],
        increasing_line_color=color_up,
        increasing_fillcolor=hex_to_rgba(color_up, 0.85),
        decreasing_line_color=color_down,
        decreasing_fillcolor=hex_to_rgba(color_down, 0.85),
        name="OHLC", hoverinfo="x+text",
        hovertext=[
            f"<b>{ticker}</b><br>Date: {d.strftime('%b %d, %Y')}<br>"
            f"Open: ${float(o):.2f}<br>High: ${float(h):.2f}<br>"
            f"Low: ${float(l):.2f}<br>Close: ${float(c):.2f}<br>"
            f"Volume: {int(v):,}"
            for d, o, h, l, c, v in zip(
                input_df.index,
                input_df["Open"].values, input_df["High"].values,
                input_df["Low"].values,  input_df["Close"].values,
                input_df["Volume"].values)],
    ), row=1, col=1)

    for window, dash, alpha in [(50, "solid", 0.55), (200, "dash", 0.40)]:
        ma = input_df["Close"].rolling(window=window).mean()
        fig.add_trace(go.Scatter(
            x=input_df.index, y=ma, mode="lines", name=f"SMA {window}",
            line=dict(width=1.3, dash=dash, color=hex_to_rgba(color_up, alpha)),
            hovertemplate=f"SMA {window}: $" + "%{y:.2f}<extra></extra>",
        ), row=1, col=1)

    vol_values = input_df["Volume"].values.astype(float)
    vol_ma20   = input_df["Volume"].rolling(window=20).mean().values
    vol_norm   = ((vol_values - np.nanmin(vol_values)) /
                  (np.nanmax(vol_values) - np.nanmin(vol_values) + 1))
    bar_colors, bar_borders = [], []
    for close_val, open_val, vn in zip(
            input_df["Close"].values, input_df["Open"].values, vol_norm):
        alpha = 0.25 + vn * 0.70
        base  = color_up if close_val >= open_val else color_down
        bar_colors.append(hex_to_rgba(base, alpha))
        bar_borders.append(hex_to_rgba(base, min(alpha + 0.15, 1.0)))

    fig.add_trace(go.Bar(
        x=input_df.index, y=input_df["Volume"],
        marker=dict(color=bar_colors, line=dict(color=bar_borders, width=0.5)),
        name="Volume",
        hovertemplate="<b>Volume</b><br>Date: %{x|%b %d, %Y}<br>"
                      "Volume: %{y:,.0f}<extra></extra>",
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=input_df.index, y=vol_ma20, mode="lines", name="Vol MA 20",
        line=dict(width=1.5, color=hex_to_rgba("#FFFFFF", 0.35), dash="dot"),
        hovertemplate="Vol MA 20: %{y:,.0f}<extra></extra>",
    ), row=2, col=1)

    start = input_df.index[0].strftime("%b %Y")
    end   = input_df.index[-1].strftime("%b %Y")
    fig.update_layout(
        title=dict(
            text=(f"<b>{name}</b> ({ticker})<br>"
                  f"<span style='font-size:13px;color:#7D8499'>"
                  f"{start} → {end} · {input_df.shape[0]:,} trading days</span>"),
            font=dict(size=22, color="white", family="Arial"),
            x=0.02, xanchor="left"),
        template="plotly_dark",
        paper_bgcolor="#06080C", plot_bgcolor="#0D1017",
        font=dict(family="Courier New", color="#7D8499"),
        height=750, width=1150, showlegend=True,
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(13,16,23,0.85)",
                    bordercolor="rgba(255,255,255,0.08)", borderwidth=1,
                    font=dict(size=11)),
        xaxis_rangeslider_visible=False, hovermode="x unified",
        margin=dict(t=90, b=40, l=60, r=30))
    for row in [1, 2]:
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.03)",
                         showgrid=True, zeroline=False, row=row, col=1)
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.04)",
                         showgrid=True, zeroline=False, row=row, col=1)
    fig.update_yaxes(title=dict(text="Price ($)",
                     font=dict(size=12, color="#7D8499")), row=1, col=1)
    fig.update_yaxes(title=dict(text="Volume",
                     font=dict(size=12, color="#7D8499")), row=2, col=1)
    fig.show()


plot_stock(df, "AAPL", "Apple Inc.", "#0A84FF")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MARKET REGIME DETECTION                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def detect_market_regimes(input_df, window=252):
    close        = input_df["Close"].copy()
    rolling_peak = close.rolling(window=window, min_periods=1).max()
    drawdown     = (close - rolling_peak) / rolling_peak
    return_200d  = close.pct_change(periods=200)
    dd_change    = drawdown.diff(periods=20)
    regime       = pd.Series("Normal", index=input_df.index)

    bear_mask       = drawdown <= -0.20
    correction_mask = (drawdown <= -0.10) & (drawdown > -0.20)
    was_bear_recent = bear_mask.rolling(window=60, min_periods=1).max().astype(bool)
    recovery_mask   = (was_bear_recent & (drawdown > -0.20)
                       & (drawdown <= -0.05) & (dd_change > 0))
    bull_mask       = (drawdown >= -0.05) & (return_200d > 0.20)

    regime[bear_mask]       = "Bear"
    regime[correction_mask] = "Correction"
    regime[recovery_mask]   = "Recovery"
    regime[bull_mask]       = "Bull"

    df_out = input_df.copy()
    df_out["rolling_peak"] = rolling_peak
    df_out["drawdown"]     = drawdown
    df_out["return_200d"]  = return_200d
    df_out["regime"]       = regime
    df_out["regime_code"]  = regime.map(
        {"Bull": 4, "Normal": 3, "Recovery": 2, "Correction": 1, "Bear": 0})
    return df_out


REGIME_COLORS = {
    "Bull":       {"bg": "rgba(0,220,130,0.12)",   "line": "#00DC82"},
    "Normal":     {"bg": "rgba(148,163,184,0.08)", "line": "#94A3B8"},
    "Recovery":   {"bg": "rgba(168,85,247,0.12)",  "line": "#A855F7"},
    "Correction": {"bg": "rgba(251,146,60,0.14)",  "line": "#FB923C"},
    "Bear":       {"bg": "rgba(255,77,106,0.14)",  "line": "#FF4D6A"},
}

def plot_market_regimes(input_df, ticker, name, accent_color):
    regime_df = detect_market_regimes(input_df)
    regime_blocks  = []
    current_regime = regime_df["regime"].iloc[0]
    block_start    = regime_df.index[0]
    for i in range(1, len(regime_df)):
        if regime_df["regime"].iloc[i] != current_regime:
            regime_blocks.append({"regime": current_regime,
                                  "start": block_start,
                                  "end": regime_df.index[i - 1]})
            current_regime = regime_df["regime"].iloc[i]
            block_start    = regime_df.index[i]
    regime_blocks.append({"regime": current_regime,
                          "start": block_start, "end": regime_df.index[-1]})

    regime_stats = {}
    for rn in ["Bull", "Normal", "Recovery", "Correction", "Bear"]:
        days = (regime_df["regime"] == rn).sum()
        regime_stats[rn] = {"days": days, "pct": days / len(regime_df) * 100}

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.55, 0.25, 0.20], vertical_spacing=0.04)

    for block in regime_blocks:
        rc = REGIME_COLORS[block["regime"]]
        for row in [1, 2]:
            fig.add_vrect(x0=block["start"], x1=block["end"],
                          fillcolor=rc["bg"], layer="below",
                          line_width=0, row=row, col=1)

    fig.add_trace(go.Scatter(
        x=regime_df.index, y=regime_df["Close"], mode="lines",
        name="Close Price", line=dict(width=1.8, color=accent_color),
        hovertemplate=(f"<b>{ticker}</b><br>Date: %{{x|%b %d, %Y}}<br>"
                       "Close: $%{y:.2f}<extra></extra>"),
    ), row=1, col=1)

    sma200 = regime_df["Close"].rolling(window=200).mean()
    fig.add_trace(go.Scatter(
        x=regime_df.index, y=sma200, mode="lines", name="SMA 200",
        line=dict(width=1.2, color="rgba(255,255,255,0.25)", dash="dash"),
        hovertemplate="SMA 200: $%{y:.2f}<extra></extra>",
    ), row=1, col=1)

    dd_pct = regime_df["drawdown"] * 100
    fig.add_trace(go.Scatter(
        x=regime_df.index, y=dd_pct, mode="lines", name="Drawdown %",
        fill="tozeroy", line=dict(width=1, color=hex_to_rgba(accent_color, 0.7)),
        fillcolor=hex_to_rgba(accent_color, 0.12),
        hovertemplate="Drawdown: %{y:.1f}%<br>Date: %{x|%b %d, %Y}<extra></extra>",
    ), row=2, col=1)

    for level, label, color in [(-10, "−10% Correction", "#FB923C"),
                                 (-20, "−20% Bear Market", "#FF4D6A")]:
        fig.add_hline(y=level, row=2, col=1,
                      line=dict(color=hex_to_rgba(color, 0.5),
                                width=1.2, dash="dash"))

    code_colors = {0: "#FF4D6A", 1: "#FB923C", 2: "#A855F7",
                   3: "#94A3B8", 4: "#00DC82"}
    fig.add_trace(go.Scatter(
        x=regime_df.index, y=regime_df["regime_code"], mode="markers",
        marker=dict(size=3,
                    color=[code_colors[c] for c in regime_df["regime_code"]],
                    opacity=0.7),
        name="Regime",
        hovertemplate="Regime: %{text}<br>Date: %{x|%b %d, %Y}<extra></extra>",
        text=regime_df["regime"],
    ), row=3, col=1)

    fig.update_yaxes(tickvals=[0, 1, 2, 3, 4],
                     ticktext=["Bear", "Correction", "Recovery", "Normal", "Bull"],
                     tickfont=dict(size=9), row=3, col=1)

    start_str = regime_df.index[0].strftime("%b %Y")
    end_str   = regime_df.index[-1].strftime("%b %Y")
    fig.update_layout(
        title=dict(
            text=(f"<b>{name}</b> ({ticker}) — Market Regime Analysis<br>"
                  f"<span style='font-size:13px;color:#7D8499'>"
                  f"{start_str} → {end_str}</span>"),
            font=dict(size=22, color="white", family="Arial"),
            x=0.02, xanchor="left"),
        template="plotly_dark",
        paper_bgcolor="#06080C", plot_bgcolor="#0D1017",
        font=dict(family="Courier New", color="#7D8499"),
        height=900, width=1200, showlegend=True,
        legend=dict(x=0.01, y=0.72, bgcolor="rgba(13,16,23,0.85)",
                    bordercolor="rgba(255,255,255,0.08)", borderwidth=1,
                    font=dict(size=10)),
        hovermode="x unified", margin=dict(t=95, b=120, l=65, r=30))
    for row in [1, 2, 3]:
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.03)",
                         showgrid=True, zeroline=False, row=row, col=1)
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.04)",
                         showgrid=True, zeroline=False, row=row, col=1)
    fig.show()


plot_market_regimes(df, "AAPL", "Apple Inc.", "#0A84FF")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  DESCRIPTIVE STATISTICS                                                  ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def compute_descriptive_stats(input_df):
    close    = input_df["Close"]
    returns  = close.pct_change().dropna()
    ann_ret  = returns.mean() * 252
    ann_vol  = returns.std() * np.sqrt(252)
    mdd      = ((close / close.cummax()) - 1).min()
    adf_pval = adfuller(close, autolag="AIC")[1]
    sharpe   = ann_ret / ann_vol
    sortino  = ann_ret / (returns[returns < 0].std() * np.sqrt(252))
    calmar   = abs(ann_ret / mdd)
    SEP      = "─" * 30
    rows = [
        ("Trading Days",    f"{len(input_df):,}"),
        ("Start Price",     f"${close.iloc[0]:.2f}"),
        ("End Price",       f"${close.iloc[-1]:.2f}"),
        ("Total Return",    f"{((close.iloc[-1]/close.iloc[0])-1)*100:.1f}%"),
        ("CAGR",            f"{((close.iloc[-1]/close.iloc[0])**(252/len(close))-1)*100:.1f}%"),
        (SEP, ""),
        ("Ann. Volatility", f"{ann_vol*100:.1f}%"),
        ("Sharpe Ratio",    f"{sharpe:.3f}"),
        ("Sortino Ratio",   f"{sortino:.3f}"),
        ("Max Drawdown",    f"{mdd*100:.1f}%"),
        ("Calmar Ratio",    f"{calmar:.3f}"),
        (SEP, ""),
        ("Skewness",        f"{sp_stats.skew(returns):.3f}"),
        ("Kurtosis",        f"{sp_stats.kurtosis(returns):.3f}"),
        ("VaR  (5%)",       f"{returns.quantile(0.05)*100:.2f}%"),
        ("CVaR (5%)",       f"{returns[returns<=returns.quantile(0.05)].mean()*100:.2f}%"),
        (SEP, ""),
        ("Best Day",        f"{returns.max()*100:.1f}%"),
        ("Worst Day",       f"{returns.min()*100:.1f}%"),
        ("Positive Days",   f"{(returns>0).mean()*100:.1f}%"),
        ("Avg Daily Range", f"{((input_df['High']-input_df['Low'])/close*100).mean():.1f}%"),
        (SEP, ""),
        ("Mean Volume",     f"{input_df['Volume'].mean():,.0f}"),
        ("Median Price",    f"${close.median():.2f}"),
        ("ADF p-value",     f"{adf_pval:.4f}"),
        ("Stationarity",    "Stationary ✅" if adf_pval <= 0.05 else "Non-Stationary ❌"),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])

def display_stats_table(input_df, ticker, name, accent_color="#0A84FF"):
    stats_df = compute_descriptive_stats(input_df)
    bg_colors, txt_colors, val_colors = [], [], []
    for i, row in stats_df.iterrows():
        is_div = row["Metric"].startswith("─")
        bg_colors.append(
            hex_to_rgba("#1A2040", 0.15) if is_div
            else (hex_to_rgba("#0E1420", 0.80) if i % 2 == 0
                  else hex_to_rgba("#111828", 0.80)))
        if is_div:
            txt_colors.append("rgba(0,0,0,0)")
            val_colors.append("rgba(0,0,0,0)")
            continue
        txt_colors.append(LABEL)
        val = str(row["Value"])
        if "❌" in val or (val.startswith("-") and "%" in val):
            val_colors.append(BEAR_COLOR)
        elif "✅" in val or ("%" in val and not val.startswith("-")):
            val_colors.append(TEAL)
        elif val.startswith("$"):
            val_colors.append(accent_color)
        else:
            val_colors.append(BRIGHT)

    close     = input_df["Close"]
    total_ret = ((close.iloc[-1] / close.iloc[0]) - 1) * 100
    fig = go.Figure(data=[go.Table(
        columnwidth=[290, 210],
        header=dict(
            values=["<b>Metric</b>", f"<b>{ticker} — Value</b>"],
            fill_color=hex_to_rgba("#0C1220", 1.0),
            font=dict(color=[accent_color]*2, size=11.5, family=CHART_FONT),
            align=["left", "right"], height=42),
        cells=dict(
            values=[stats_df["Metric"], stats_df["Value"]],
            fill_color=[bg_colors, bg_colors],
            font=dict(color=[txt_colors, val_colors], size=11.5, family=CHART_FONT),
            align=["left", "right"], height=29),
    )])
    fig.update_layout(
        title=dict(
            text=(f"<b>{name} ({ticker}) — Descriptive Statistics</b><br>"
                  f"<span style='font-size:13px;color:#7D8499'>"
                  f"15-Year Summary · Total Return {total_ret:.1f}%</span>"),
            x=0.02),
        paper_bgcolor=BG_PAPER,
        font=dict(family=CHART_FONT, color=LABEL, size=11),
        height=900, width=820, margin=dict(t=95, b=30, l=22, r=22))
    fig.show()


display_stats_table(df, TICKER, TICKER_NAME)

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  DATA QUALITY REPORT                                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def missing_value_report(input_df, ticker):
    print("=" * 70)
    print("  DATA QUALITY REPORT")
    print("=" * 70)
    nan_total  = input_df.isnull().sum().sum()
    inf_total  = np.isinf(input_df.select_dtypes(np.number)).sum().sum()
    zero_price = (input_df[["Open", "High", "Low", "Close"]] == 0).sum().sum()
    zero_vol   = (input_df["Volume"] == 0).sum()
    neg_price  = (input_df[["Open", "High", "Low", "Close"]] < 0).sum().sum()
    neg_vol    = (input_df["Volume"] < 0).sum()
    status     = ("✅ Clean"
                  if (nan_total + inf_total + neg_price + neg_vol) == 0
                  else "⚠️ Needs Attention")
    report = pd.DataFrame([{
        "Ticker": ticker, "Rows": len(input_df),
        "NaN": nan_total, "Inf": inf_total,
        "Zero Price": zero_price, "Zero Volume": zero_vol,
        "Negative": neg_price + neg_vol, "Status": status,
    }])
    print(report.to_string(index=False))
    print("=" * 70)
    return report


missing_report = missing_value_report(df, "AAPL")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  2. FEATURE ENGINEERING  (40+ indicators)                               ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def add_features(input_df):
    input_df = input_df.copy()
    c = input_df["Close"]
    h = input_df["High"]
    l = input_df["Low"]
    v = input_df["Volume"]

    # ── A. Trend ──────────────────────────────────────────────────────────
    for w in [5, 10, 20, 50]:
        input_df[f"SMA_{w}"]          = c.rolling(w).mean()
        input_df[f"price_to_SMA_{w}"] = c / (input_df[f"SMA_{w}"] + 1e-9)

    input_df["EMA_12"]    = c.ewm(span=12, adjust=False).mean()
    input_df["EMA_26"]    = c.ewm(span=26, adjust=False).mean()
    input_df["MACD"]      = input_df["EMA_12"] - input_df["EMA_26"]
    input_df["MACD_sig"]  = input_df["MACD"].ewm(span=9, adjust=False).mean()
    input_df["MACD_hist"] = input_df["MACD"] - input_df["MACD_sig"]
    input_df["MACD_norm"] = input_df["MACD"] / (c + 1e-9)

    # ── B. Momentum ───────────────────────────────────────────────────────
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    input_df["RSI_14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    for w in [6, 14]:
        lo = l.rolling(w).min()
        hi = h.rolling(w).max()
        input_df[f"Stoch_K_{w}"] = 100 * (c - lo) / (hi - lo + 1e-9)
        input_df[f"Stoch_D_{w}"] = input_df[f"Stoch_K_{w}"].rolling(3).mean()

    input_df["WilliamsR"] = (-100 * (h.rolling(14).max() - c) /
                              (h.rolling(14).max() - l.rolling(14).min() + 1e-9))

    for w in [5, 10, 20]:
        input_df[f"ROC_{w}"] = c.pct_change(w) * 100

    # ── C. Volatility ─────────────────────────────────────────────────────
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    input_df["BB_upper"] = bb_mid + 2 * bb_std
    input_df["BB_lower"] = bb_mid - 2 * bb_std
    input_df["BB_width"] = ((input_df["BB_upper"] - input_df["BB_lower"]) /
                             (bb_mid + 1e-9))
    input_df["BB_pct"]   = ((c - input_df["BB_lower"]) /
                             (input_df["BB_upper"] - input_df["BB_lower"] + 1e-9))

    tr = pd.concat([(h - l), (h - c.shift()).abs(),
                    (l - c.shift()).abs()], axis=1).max(axis=1)
    input_df["ATR_14"]   = tr.rolling(14).mean()
    input_df["ATR_norm"] = input_df["ATR_14"] / (c + 1e-9)

    log_ret           = np.log(c / c.shift())
    input_df["HV_10"] = log_ret.rolling(10).std() * np.sqrt(252)
    input_df["HV_20"] = log_ret.rolling(20).std() * np.sqrt(252)

    # ── D. Volume ─────────────────────────────────────────────────────────
    obv = (np.sign(c.diff()) * v).fillna(0).cumsum()
    input_df["OBV_ratio"] = obv / (obv.rolling(20).mean().abs() + 1e-9)
    input_df["Vol_ratio"] = v / (v.rolling(20).mean() + 1e-9)

    mfm = ((c - l) - (h - c)) / (h - l + 1e-9)
    input_df["CMF_20"] = ((mfm * v).rolling(20).sum() /
                          (v.rolling(20).sum() + 1e-9))

    # ── E. Lag returns ────────────────────────────────────────────────────
    for lag in [1, 2, 3, 5, 10, 20]:
        input_df[f"ret_lag_{lag}"] = np.log(c / c.shift(lag))

    # ── F. Calendar ───────────────────────────────────────────────────────
    input_df["day_of_week"] = input_df.index.dayofweek / 4.0
    input_df["month"]       = (input_df.index.month - 1) / 11.0

    # ── G. Candle body / wick ─────────────────────────────────────────────
    input_df["body_size"]  = (c - input_df["Open"]).abs() / (h - l + 1e-9)
    input_df["upper_wick"] = (h - c.clip(lower=input_df["Open"])) / (h - l + 1e-9)
    input_df["lower_wick"] = (c.clip(upper=input_df["Open"]) - l) / (h - l + 1e-9)

    input_df.dropna(inplace=True)
    input_df.reset_index(inplace=True)
    return input_df


df_feat = add_features(df)
print(f"✅ Features built: {df_feat.shape[1]} columns × {df_feat.shape[0]} rows")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  3. LOG-RETURN TARGETS                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def add_log_return_targets(input_df):
    input_df = input_df.copy()
    c = input_df["Close"]
    for horizon in HORIZONS:
        input_df[f"Target_{horizon}"] = np.log(c.shift(-horizon) / c)
    input_df.dropna(subset=TARGET_COLS, inplace=True)
    input_df.reset_index(drop=True, inplace=True)
    return input_df


new_df = add_log_return_targets(df_feat)

EXCLUDE      = (["Date"]
                + [f"SMA_{w}" for w in [5, 10, 20, 50]]
                + ["BB_upper", "BB_lower", "EMA_12", "EMA_26"]
                + TARGET_COLS)
FEATURE_COLS = [c for c in new_df.columns if c not in EXCLUDE]
print(f"✅ Final feature count: {len(FEATURE_COLS)}")
print(f"   Features: {FEATURE_COLS}")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  4. CHRONOLOGICAL SPLIT  70 / 15 / 15                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def split_data(input_df, train_r=0.70, val_r=0.15):
    n         = len(input_df)
    train_end = int(n * train_r)
    val_end   = int(n * (train_r + val_r))
    tr = input_df.iloc[:train_end].reset_index(drop=True)
    va = input_df.iloc[train_end:val_end].reset_index(drop=True)
    te = input_df.iloc[val_end:].reset_index(drop=True)
    print("=" * 70)
    print("  SPLIT SUMMARY  (Chronological | 70 / 15 / 15)")
    print("=" * 70)
    for label, split in [("Train", tr), ("Val", va), ("Test", te)]:
        print(f"  {label:<6}: {len(split):>5} rows")
    print(f"  Total : {n}")
    print("=" * 70)
    return tr, va, te


train_df, val_df, test_df = split_data(new_df)
test_close_prices = test_df["Close"].values

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  5. ROBUST SCALING  (fit on train only)                                  ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def scale_data(train_df, val_df, test_df):
    feat_scaler = RobustScaler()
    tgt_scaler  = RobustScaler()
    feat_scaler.fit(train_df[FEATURE_COLS])
    tgt_scaler.fit(train_df[TARGET_COLS])

    def apply(input_df):
        sf = feat_scaler.transform(input_df[FEATURE_COLS])
        st = tgt_scaler.transform(input_df[TARGET_COLS])
        return pd.DataFrame(np.hstack([sf, st]),
                            columns=FEATURE_COLS + TARGET_COLS)

    tr, va, te = apply(train_df), apply(val_df), apply(test_df)
    print(f"✅ Scaled — Train: {tr.shape} | Val: {va.shape} | Test: {te.shape}")
    return tr, va, te, feat_scaler, tgt_scaler


train_sc, val_sc, test_sc, feat_scaler, tgt_scaler = scale_data(
    train_df, val_df, test_df)

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  6. SEQUENCE BUILDER                                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def create_sequences(input_df, seq_len=SEQ_LEN):
    feat = input_df[FEATURE_COLS].values
    tgt  = input_df[TARGET_COLS].values
    X, y = [], []
    for i in range(seq_len, len(input_df)):
        X.append(feat[i - seq_len : i])
        y.append(tgt[i])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


X_train, y_train = create_sequences(train_sc)
X_val,   y_val   = create_sequences(val_sc)
X_test,  y_test  = create_sequences(test_sc)

test_close_seq = test_close_prices[SEQ_LEN:]
assert len(test_close_seq) == X_test.shape[0], (
    f"Shape mismatch! test_close_seq={len(test_close_seq)} vs "
    f"X_test={X_test.shape[0]}")

print("=" * 70)
print("  SEQUENCE SHAPES")
print("=" * 70)
print(f"  X_train        : {X_train.shape}")
print(f"  X_val          : {X_val.shape}")
print(f"  X_test         : {X_test.shape}")
print(f"  test_close_seq : {test_close_seq.shape}  ✅ aligned")
print("=" * 70)

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  7. TEMPORAL ATTENTION LAYER  (Shared by LSTM model)                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝
class TemporalAttention(Layer):
    """Bahdanau-style soft attention over T time steps."""
    def __init__(self, units=128, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.W = Dense(units, use_bias=True)
        self.V = Dense(1,     use_bias=False)

    def call(self, x):
        score   = self.V(tf.nn.tanh(self.W(x)))
        alpha   = tf.nn.softmax(score, axis=1)
        context = tf.reduce_sum(alpha * x, axis=1)
        return context, alpha

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  8A. LSTM BASELINE MODEL                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def build_lstm_model(seq_len, n_feat, n_out, lstm_units=256, attn_units=128):
    inputs = Input(shape=(seq_len, n_feat), name="Input")

    x1 = LSTM(lstm_units, return_sequences=True, name="LSTM_1")(inputs)
    x1 = LayerNormalization(name="LN_1")(x1)

    x2 = LSTM(lstm_units, return_sequences=True, name="LSTM_2")(x1)
    x2 = LayerNormalization(name="LN_2")(x2)

    x3 = LSTM(lstm_units, return_sequences=True, name="LSTM_3")(x2)
    x3 = LayerNormalization(name="LN_3")(x3)
    x3 = Add(name="Residual")([x3, x1])

    context, _ = TemporalAttention(units=attn_units,
                                    name="Temporal_Attention")(x3)

    x = Dense(128, name="Dense_1")(context)
    x = Activation("gelu", name="GELU_1")(x)
    x = Dropout(0.25, name="Dropout_1")(x)

    x = Dense(64, name="Dense_2")(x)
    x = Activation("gelu", name="GELU_2")(x)
    x = Dropout(0.125, name="Dropout_2")(x)

    outputs = Dense(n_out, activation="linear", name="Output")(x)
    model   = Model(inputs, outputs, name="LSTM_Attn_Baseline")
    model.compile(optimizer=Adam(learning_rate=1e-3, clipnorm=1.0),
                  loss="huber", metrics=["mae"])
    return model


lstm_model = build_lstm_model(SEQ_LEN, len(FEATURE_COLS), len(TARGET_COLS))
lstm_model.summary()

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  8B. TFT BUILDING BLOCKS                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class GLU(Layer):
    """Gated Linear Unit  —  a * sigmoid(b)."""
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.fc    = Dense(units * 2)

    def call(self, x):
        h = self.fc(x)
        a, b = h[..., :self.units], h[..., self.units:]
        return a * tf.sigmoid(b)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg


class GRN(Layer):
    """
    Gated Residual Network.
    Linear → ELU → Linear → GLU → LayerNorm + skip
    """
    def __init__(self, d_in, d_hid, d_out, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.fc1  = Dense(d_hid)
        self.elu  = ELU()
        self.drop = Dropout(dropout)
        self.fc2  = Dense(d_out)
        self.glu  = GLU(d_out)
        self.norm = LayerNormalization()
        self.skip = Dense(d_out, use_bias=False) if d_in != d_out else None
        self._dropout_rate = dropout

    def call(self, x, training=False):
        res = self.skip(x) if self.skip is not None else x
        h   = self.drop(self.elu(self.fc1(x)), training=training)
        h   = self.glu(self.fc2(h))
        return self.norm(h + res)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"dropout": self._dropout_rate})
        return cfg


class VariableSelectionNetwork(Layer):
    """
    Learns per-feature importance weights at every timestep.
    Input : (B, T, n_vars, d_model)
    Output: (B, T, d_model), weights (B, T, n_vars)
    """
    def __init__(self, n_vars, d_model, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.n_vars   = n_vars
        self.d_model  = d_model
        self._dropout = dropout
        self.var_grns = [GRN(d_model, d_model, d_model, dropout,
                             name=f"vsn_grn_{i}")
                         for i in range(n_vars)]
        self.wgt_grn  = GRN(n_vars * d_model, d_model, n_vars, dropout,
                            name="vsn_weight_grn")

    def call(self, x, training=False):
        # x: (B, T, n_vars, d_model)
        B  = tf.shape(x)[0]
        T  = tf.shape(x)[1]
        V  = self.n_vars
        D  = self.d_model

        proc = tf.stack(
            [self.var_grns[i](x[:, :, i, :], training=training)
             for i in range(V)], axis=2)              # (B, T, V, D)

        flat    = tf.reshape(x, [B, T, V * D])
        weights = tf.nn.softmax(
            self.wgt_grn(flat, training=training), axis=-1)  # (B, T, V)

        out = tf.reduce_sum(proc * tf.expand_dims(weights, -1), axis=2)  # (B, T, D)
        return out, weights

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"n_vars": self.n_vars, "d_model": self.d_model,
                    "dropout": self._dropout})
        return cfg


class SinusoidalPE(Layer):
    """Sinusoidal positional encoding."""
    def __init__(self, d_model, max_len=500, **kwargs):
        super().__init__(**kwargs)
        pos = np.arange(max_len)[:, np.newaxis]
        div = np.exp(np.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe  = np.zeros((max_len, d_model), dtype=np.float32)
        pe[:, 0::2] = np.sin(pos * div)
        pe[:, 1::2] = np.cos(pos * div)
        self.pe = tf.constant(pe[np.newaxis], dtype=tf.float32)
        self._d_model = d_model

    def call(self, x):
        T = tf.shape(x)[1]
        return x + self.pe[:, :T, :]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"d_model": self._d_model})
        return cfg


class TFTBlock(Layer):
    """
    One TFT Transformer block:
      Causal multi-head self-attention → GRN gate + LN
      GRN feed-forward                 → LN
    """
    def __init__(self, d_model, n_heads, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model   = d_model
        self.n_heads   = n_heads
        self._dropout  = dropout
        self.mha       = MultiHeadAttention(num_heads=n_heads,
                                             key_dim=d_model // n_heads,
                                             dropout=dropout)
        self.gate_attn = GRN(d_model, d_model, d_model, dropout,
                             name=f"{kwargs.get('name','tft')}_grn_attn")
        self.norm1     = LayerNormalization()
        self.ffn       = GRN(d_model, d_model * 2, d_model, dropout,
                             name=f"{kwargs.get('name','tft')}_grn_ffn")
        self.norm2     = LayerNormalization()

    def call(self, x, training=False):
        T    = tf.shape(x)[1]
        # causal mask: prevent attending to future positions
        mask = 1 - tf.linalg.band_part(
            tf.ones((T, T), dtype=tf.float32), -1, 0)
        mask = tf.reshape(mask, [1, 1, T, T]) * -1e9

        a = self.mha(x, x, x, attention_mask=mask, training=training)
        a = self.gate_attn(a, training=training)
        x = self.norm1(x + a)
        x = self.norm2(x + self.ffn(x, training=training))
        return x

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"d_model": self.d_model, "n_heads": self.n_heads,
                    "dropout": self._dropout})
        return cfg


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  8B. TFT PROPOSED MODEL  (Functional API)                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def build_tft_model(seq_len, n_feat, n_out,
                    d_model=128, n_heads=4, n_layers=2, dropout=0.1):
    """
    Temporal Fusion Transformer:
      ① Feature projection  Linear(1 → d_model) per feature
      ② VSN                 per-var GRN + weight GRN + softmax
      ③ LSTM encoder        2-layer LSTM + GRN gate + LN + skip
      ④ Positional encoding sinusoidal PE
      ⑤ Causal TFT blocks   × n_layers
      ⑥ Output head         last step → GRN → Dense(n_out)
    """
    inputs = Input(shape=(seq_len, n_feat), name="TFT_Input")

    # ① Project each feature scalar → d_model
    # expand: (B, T, F) → (B, T, F, 1) → (B, T, F, d_model)
    x_exp  = tf.keras.layers.Lambda(
        lambda z: tf.expand_dims(z, -1), name="ExpandDim")(inputs)
    x_emb  = Dense(d_model, name="FeatProj")(x_exp)          # (B, T, F, d)

    # ② VSN → (B, T, d_model)
    vsn          = VariableSelectionNetwork(n_feat, d_model, dropout, name="VSN")
    z, vsn_wgts  = vsn(x_emb)                                 # (B, T, d)

    # ③ LSTM encoder
    h = LSTM(d_model, return_sequences=True, dropout=dropout,
             name="LSTM_Enc1")(z)
    h = LSTM(d_model, return_sequences=True, dropout=dropout,
             name="LSTM_Enc2")(h)

    # GRN gate + LayerNorm + skip connection from VSN
    grn_lstm = GRN(d_model, d_model, d_model, dropout, name="LSTM_GRN")
    h        = grn_lstm(h)
    h        = LayerNormalization(name="LSTM_LN")(h + z)      # gated skip

    # ④ Positional encoding
    pe = SinusoidalPE(d_model, name="PosEnc")
    h  = pe(h)

    # ⑤ Causal TFT blocks
    for i in range(n_layers):
        blk = TFTBlock(d_model, n_heads, dropout, name=f"TFTBlock_{i}")
        h   = tf.keras.layers.Lambda(
            lambda inputs_: blk(inputs_[0], training=inputs_[1]),
            name=f"TFTBlock_{i}_call")([h, False])

    # ⑥ Output head — last time step only
    last     = tf.keras.layers.Lambda(
        lambda z_: z_[:, -1, :], name="LastStep")(h)           # (B, d)
    grn_out  = GRN(d_model, d_model, d_model, dropout, name="OutGRN")
    last     = grn_out(last)
    outputs  = Dense(n_out, activation="linear", name="TFT_Output")(last)

    model = Model(inputs, outputs, name="TemporalFusionTransformer")
    model.compile(
        optimizer=Adam(learning_rate=5e-4, clipnorm=1.0),
        loss="huber",
        metrics=["mae"],
    )
    return model


# ── Because of the Lambda trick for training flag, let us use a cleaner
#    subclassing approach for the TFT blocks to avoid graph issues ──────────
class TFTModel(tf.keras.Model):
    """
    Clean subclassed TFT model with get_config() for serialization.
    """
    def __init__(self, n_feat, n_out,
                 d_model=128, n_heads=4, n_layers=2, dropout=0.1, **kwargs):
        super().__init__(name="TemporalFusionTransformer", **kwargs)
        # store all constructor args for get_config()
        self.n_feat  = n_feat
        self.n_out   = n_out
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers= n_layers
        self.dropout = dropout

        self.feat_proj = Dense(d_model, name="FeatProj")
        self.vsn       = VariableSelectionNetwork(n_feat, d_model, dropout,
                                                   name="VSN")
        self.lstm1     = LSTM(d_model, return_sequences=True, dropout=dropout,
                              name="LSTM_Enc1")
        self.lstm2     = LSTM(d_model, return_sequences=True, dropout=dropout,
                              name="LSTM_Enc2")
        self.lstm_grn  = GRN(d_model, d_model, d_model, dropout, name="LSTM_GRN")
        self.lstm_norm = LayerNormalization(name="LSTM_LN")
        self.pos_enc   = SinusoidalPE(d_model, name="PosEnc")
        self.blocks    = [TFTBlock(d_model, n_heads, dropout,
                                   name=f"TFTBlock_{i}")
                          for i in range(n_layers)]
        self.out_grn   = GRN(d_model, d_model, d_model, dropout, name="OutGRN")
        self.head      = Dense(n_out, activation="linear", name="TFT_Output")

    def call(self, x, training=False):
        # ① Feature projection (B, T, F) → (B, T, F, d_model)
        x_emb = self.feat_proj(tf.expand_dims(x, -1))

        # ② VSN → (B, T, d_model)
        z, _ = self.vsn(x_emb, training=training)

        # ③ LSTM encoder
        h = self.lstm1(z, training=training)
        h = self.lstm2(h, training=training)
        h = self.lstm_grn(h, training=training)
        h = self.lstm_norm(h + z)

        # ④ PE + ⑤ TFT blocks
        h = self.pos_enc(h)
        for blk in self.blocks:
            h = blk(h, training=training)

        # ⑥ Last step → output
        last = h[:, -1, :]
        last = self.out_grn(last, training=training)
        return self.head(last)

    def get_config(self):
        config = super().get_config()
        config.update({
            "n_feat"  : self.n_feat,
            "n_out"   : self.n_out,
            "d_model" : self.d_model,
            "n_heads" : self.n_heads,
            "n_layers": self.n_layers,
            "dropout" : self.dropout,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


# ── Instantiate TFT ──────────────────────────────────────────────────────────
tft_model = TFTModel(
    n_feat   = len(FEATURE_COLS),
    n_out    = len(TARGET_COLS),
    d_model  = 128,
    n_heads  = 4,
    n_layers = 2,
    dropout  = 0.1,
)
tft_model.compile(
    optimizer=Adam(learning_rate=5e-4, clipnorm=1.0),
    loss="huber",
    metrics=["mae"],
)

# Build weights
_ = tft_model(X_train[:1])
tft_model.summary()

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  9. LR SCHEDULE                                                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def cosine_lr(epoch, total=EPOCHS, lr_max=1e-3, lr_min=1e-6):
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + np.cos(np.pi * epoch / total))


def cosine_lr_tft(epoch, total=EPOCHS, lr_max=5e-4, lr_min=1e-6):
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + np.cos(np.pi * epoch / total))

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  10A. TRAIN LSTM BASELINE                                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝
print("\n" + "=" * 70)
print("  🚀 TRAINING  LSTM BASELINE")
print("=" * 70)

lstm_callbacks = [
    EarlyStopping(monitor="val_loss", patience=25,
                  restore_best_weights=True, verbose=1),
    LearningRateScheduler(cosine_lr, verbose=0),
    ModelCheckpoint(CHECKPOINT_LSTM, monitor="val_loss",
                    save_best_only=True, verbose=1),
]

t0 = time.time()
lstm_history = lstm_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS, batch_size=BATCH_SIZE,
    callbacks=lstm_callbacks, shuffle=True, verbose=1,
)
lstm_time = time.time() - t0
print(f"\n✅ LSTM done in {lstm_time/60:.2f} min | "
      f"best epoch: {np.argmin(lstm_history.history['val_loss'])+1}")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  10B. TRAIN TFT PROPOSED MODEL                                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝
print("\n" + "=" * 70)
print("  🚀 TRAINING  TEMPORAL FUSION TRANSFORMER (Proposed)")
print("=" * 70)

# ── Change checkpoint path from .keras to .weights.h5 ──────────────────────
CHECKPOINT_TFT = os.path.join(CHECKPOINT_DIR, "best_tft_model.weights.h5")

# ── TFT callbacks (save_weights_only=True avoids full serialization) ────────
tft_callbacks = [
    EarlyStopping(monitor="val_loss", patience=25,
                  restore_best_weights=True, verbose=1),
    LearningRateScheduler(cosine_lr_tft, verbose=0),
    ModelCheckpoint(CHECKPOINT_TFT, monitor="val_loss",
                    save_best_only=True,
                    save_weights_only=True,   # ← key fix
                    verbose=1),
]

t1 = time.time()
tft_history = tft_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS, batch_size=BATCH_SIZE,
    callbacks=tft_callbacks, shuffle=True, verbose=1,
)
tft_time = time.time() - t1
print(f"\n✅ TFT done in {tft_time/60:.2f} min | "
      f"best epoch: {np.argmin(tft_history.history['val_loss'])+1}")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  11. EVALUATION  (both models)                                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def evaluate_model(model, X_test, y_test, tgt_scaler, close_prices,
                   model_name="Model"):
    y_pred_sc = model.predict(X_test, verbose=0)
    y_pred_lr = tgt_scaler.inverse_transform(y_pred_sc)
    y_true_lr = tgt_scaler.inverse_transform(y_test)

    close_col  = close_prices.reshape(-1, 1)
    y_pred_usd = close_col * np.exp(y_pred_lr)
    y_true_usd = close_col * np.exp(y_true_lr)

    print("=" * 70)
    print(f"  TEST SET EVALUATION  —  {model_name}")
    print("=" * 70)
    rows = []
    for i, col in enumerate(TARGET_COLS):
        mae  = mean_absolute_error(y_true_usd[:, i], y_pred_usd[:, i])
        rmse = np.sqrt(mean_squared_error(y_true_usd[:, i], y_pred_usd[:, i]))
        r2   = r2_score(y_true_usd[:, i], y_pred_usd[:, i])
        mape = (np.mean(np.abs((y_true_usd[:, i] - y_pred_usd[:, i]) /
                                (y_true_usd[:, i] + 1e-9))) * 100)
        dir_true = np.sign(y_true_lr[:, i])
        dir_pred = np.sign(y_pred_lr[:, i])
        da       = np.mean(dir_true == dir_pred) * 100
        rows.append({"Target": col, "MAE ($)": f"{mae:.4f}",
                     "RMSE ($)": f"{rmse:.4f}", "MAPE (%)": f"{mape:.2f}",
                     "R²": f"{r2:.4f}", "Dir Acc": f"{da:.1f}%"})

    res_df = pd.DataFrame(rows)
    print(res_df.to_string(index=False))
    print("=" * 70)
    return res_df, y_pred_usd, y_true_usd, y_pred_lr, y_true_lr


# ── Evaluate LSTM ─────────────────────────────────────────────────────────────
lstm_res, lstm_pred_usd, y_true_usd, lstm_pred_lr, y_true_lr = evaluate_model(
    lstm_model, X_test, y_test, tgt_scaler, test_close_seq, "LSTM Baseline")

# ── Evaluate TFT ──────────────────────────────────────────────────────────────
tft_res, tft_pred_usd, _, tft_pred_lr, _ = evaluate_model(
    tft_model, X_test, y_test, tgt_scaler, test_close_seq,
    "Temporal Fusion Transformer (Proposed)")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  12. TOMORROW'S PRICE FORECAST                                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def predict_next(model, df_scaled, tgt_scaler, last_close,
                 seq_len=SEQ_LEN, model_name="Model"):
    last_seq   = df_scaled[FEATURE_COLS].values[-seq_len:]
    X_next     = last_seq.reshape(1, seq_len, len(FEATURE_COLS)).astype(np.float32)
    lr_pred_sc = model.predict(X_next, verbose=0)
    lr_pred    = tgt_scaler.inverse_transform(lr_pred_sc)
    price_preds = last_close * np.exp(lr_pred[0])

    print("=" * 70)
    print(f"  NEXT PRICE FORECAST  —  {model_name}")
    print(f"  Last Close = ${last_close:.2f}")
    print("=" * 70)
    for horizon, p in zip(HORIZONS, price_preds):
        change = p - last_close
        pct    = change / last_close * 100
        arrow  = "▲" if change >= 0 else "▼"
        print(f"  t+{horizon:<2} ({horizon} day{'s' if horizon > 1 else ' '} ahead) : "
              f"${p:.2f}  {arrow} {abs(pct):.2f}%")
    print("=" * 70)
    return price_preds


last_close = new_df["Close"].iloc[-1]

print("\n")
lstm_next = predict_next(lstm_model, test_sc, tgt_scaler, last_close,
                          model_name="LSTM Baseline")
print("\n")
tft_next  = predict_next(tft_model, test_sc, tgt_scaler, last_close,
                          model_name="TFT Proposed")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  13. PLOTS                                                               ║
# ╚══════════════════════════════════════════════════════════════════════════╝
COLORS = {
    "lstm" : {"main": "royalblue",    "dash": "lightblue"},
    "tft"  : {"main": "mediumseagreen", "dash": "lightgreen"},
    "true" : "#E2E5ED",
}

# ── A. Training curves — LSTM vs TFT ─────────────────────────────────────────
fig_hist = make_subplots(rows=1, cols=2,
                          subplot_titles=["Huber Loss (Train vs Val)",
                                          "MAE (Train vs Val)"])
for series, label, color in [
    (lstm_history.history["loss"],     "LSTM Train",  "royalblue"),
    (lstm_history.history["val_loss"], "LSTM Val",    "steelblue"),
    (tft_history.history["loss"],      "TFT Train",   "mediumseagreen"),
    (tft_history.history["val_loss"],  "TFT Val",     "lightgreen"),
]:
    fig_hist.add_trace(
        go.Scatter(y=series, name=label, line=dict(color=color, width=1.6)),
        row=1, col=1)

for series, label, color in [
    (lstm_history.history["mae"],     "LSTM Train MAE", "royalblue"),
    (lstm_history.history["val_mae"], "LSTM Val MAE",   "steelblue"),
    (tft_history.history["mae"],      "TFT Train MAE",  "mediumseagreen"),
    (tft_history.history["val_mae"],  "TFT Val MAE",    "lightgreen"),
]:
    fig_hist.add_trace(
        go.Scatter(y=series, name=label, line=dict(color=color, width=1.6)),
        row=1, col=2)

fig_hist.update_layout(
    title=f"<b>{TICKER_NAME} — Training History: LSTM vs TFT</b>",
    template="plotly_dark", paper_bgcolor=BG_PAPER,
    height=420, width=1150,
    legend=dict(bgcolor="rgba(13,16,23,0.85)", font=dict(size=10)))
fig_hist.show()

# ── B. Predicted vs Actual $ prices ──────────────────────────────────────────
subtitles = [f"Target_{h} — {h}-day ahead ($)" for h in HORIZONS]
fig_pred  = make_subplots(rows=3, cols=1, shared_xaxes=True,
                           subplot_titles=subtitles)

for i, col in enumerate(TARGET_COLS):
    fig_pred.add_trace(
        go.Scatter(y=y_true_usd[:, i], name=f"Actual",
                   line=dict(color=COLORS["true"], width=1.6),
                   showlegend=(i == 0)), row=i+1, col=1)
    fig_pred.add_trace(
        go.Scatter(y=lstm_pred_usd[:, i], name=f"LSTM",
                   line=dict(color="royalblue", dash="dash", width=1.2),
                   showlegend=(i == 0)), row=i+1, col=1)
    fig_pred.add_trace(
        go.Scatter(y=tft_pred_usd[:, i], name=f"TFT",
                   line=dict(color="mediumseagreen", dash="dot", width=1.2),
                   showlegend=(i == 0)), row=i+1, col=1)

fig_pred.update_layout(
    title=f"<b>{TICKER_NAME} — Predicted vs Actual Prices (Test Set)</b><br>"
          f"<span style='font-size:13px;color:#7D8499'>LSTM Baseline vs TFT Proposed</span>",
    template="plotly_dark", paper_bgcolor=BG_PAPER,
    height=900, width=1150, hovermode="x unified",
    legend=dict(bgcolor="rgba(13,16,23,0.85)", font=dict(size=11)))
fig_pred.show()

# ── C. MAPE Comparison Bar Chart ─────────────────────────────────────────────
lstm_mapes = [float(lstm_res[lstm_res["Target"] == f"Target_{h}"]["MAPE (%)"].values[0])
              for h in HORIZONS]
tft_mapes  = [float(tft_res[tft_res["Target"] == f"Target_{h}"]["MAPE (%)"].values[0])
              for h in HORIZONS]

fig_mape = go.Figure()
x_labels = [f"{h}-Day" for h in HORIZONS]
fig_mape.add_trace(go.Bar(
    x=x_labels, y=lstm_mapes, name="LSTM Baseline",
    marker_color="royalblue", opacity=0.85,
    text=[f"{v:.2f}%" for v in lstm_mapes], textposition="outside"))
fig_mape.add_trace(go.Bar(
    x=x_labels, y=tft_mapes, name="TFT Proposed",
    marker_color="mediumseagreen", opacity=0.85,
    text=[f"{v:.2f}%" for v in tft_mapes], textposition="outside"))

fig_mape.add_hline(y=15, line=dict(color="royalblue", dash="dash", width=1.5),
                   annotation_text="LSTM target 15%",
                   annotation_font=dict(color="royalblue", size=10))
fig_mape.add_hline(y=10, line=dict(color="mediumseagreen", dash="dash", width=1.5),
                   annotation_text="TFT target 10%",
                   annotation_font=dict(color="mediumseagreen", size=10))

fig_mape.update_layout(
    title=f"<b>{TICKER_NAME} — MAPE (%) Comparison: LSTM vs TFT</b>",
    template="plotly_dark", paper_bgcolor=BG_PAPER,
    barmode="group", height=480, width=800,
    xaxis_title="Forecast Horizon", yaxis_title="MAPE (%)",
    legend=dict(bgcolor="rgba(13,16,23,0.85)", font=dict(size=11)))
fig_mape.show()

# ── D. TFT Relative Improvement over LSTM ────────────────────────────────────
improvements = [(l - t) / (l + 1e-9) * 100
                for l, t in zip(lstm_mapes, tft_mapes)]
colors_imp   = ["mediumseagreen" if v > 0 else "#FF4D6A" for v in improvements]

fig_imp = go.Figure(go.Bar(
    x=[f"{h}-Day" for h in HORIZONS], y=improvements,
    marker_color=colors_imp, opacity=0.85,
    text=[f"{v:+.1f}%" for v in improvements], textposition="outside"))
fig_imp.add_hline(y=0, line=dict(color="white", width=0.8))
fig_imp.update_layout(
    title=f"<b>{TICKER_NAME} — TFT Relative Improvement over LSTM (%)</b>",
    template="plotly_dark", paper_bgcolor=BG_PAPER,
    height=400, width=700,
    xaxis_title="Forecast Horizon",
    yaxis_title="Improvement (%)")
fig_imp.show()

# ── E. Scatter: Predicted vs Actual ──────────────────────────────────────────
fig_sc = make_subplots(
    rows=2, cols=3,
    subplot_titles=[f"LSTM {h}-Day" for h in HORIZONS] +
                   [f"TFT  {h}-Day" for h in HORIZONS])

for i, col in enumerate(TARGET_COLS):
    for row_idx, (pred, mname) in enumerate(
            [(lstm_pred_usd, "LSTM"), (tft_pred_usd, "TFT")]):
        color = "royalblue" if mname == "LSTM" else "mediumseagreen"
        mn = min(y_true_usd[:, i].min(), pred[:, i].min())
        mx = max(y_true_usd[:, i].max(), pred[:, i].max())
        r2 = r2_score(y_true_usd[:, i], pred[:, i])
        fig_sc.add_trace(
            go.Scatter(x=y_true_usd[:, i], y=pred[:, i],
                       mode="markers", name=mname,
                       marker=dict(color=color, size=3, opacity=0.4),
                       showlegend=(i == 0 and row_idx == 0)),
            row=row_idx+1, col=i+1)
        fig_sc.add_trace(
            go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
                       line=dict(color="white", dash="dot", width=1),
                       showlegend=False),
            row=row_idx+1, col=i+1)

fig_sc.update_layout(
    title=f"<b>{TICKER_NAME} — Actual vs Predicted Scatter: LSTM vs TFT</b>",
    template="plotly_dark", paper_bgcolor=BG_PAPER,
    height=700, width=1150)
fig_sc.show()

# ── F. Residual Error Distribution ───────────────────────────────────────────
fig_err = make_subplots(rows=1, cols=3,
                         subplot_titles=[f"APE {h}-Day" for h in HORIZONS])
for i in range(len(TARGET_COLS)):
    lstm_ape = (np.abs(y_true_usd[:, i] - lstm_pred_usd[:, i]) /
                (y_true_usd[:, i] + 1e-9) * 100)
    tft_ape  = (np.abs(y_true_usd[:, i] - tft_pred_usd[:, i]) /
                (y_true_usd[:, i] + 1e-9) * 100)
    fig_err.add_trace(
        go.Histogram(x=lstm_ape, name=f"LSTM (μ={lstm_ape.mean():.2f}%)",
                     marker_color="royalblue", opacity=0.65, nbinsx=60,
                     showlegend=(i == 0)), row=1, col=i+1)
    fig_err.add_trace(
        go.Histogram(x=tft_ape, name=f"TFT  (μ={tft_ape.mean():.2f}%)",
                     marker_color="mediumseagreen", opacity=0.65, nbinsx=60,
                     showlegend=(i == 0)), row=1, col=i+1)

fig_err.update_layout(
    title=f"<b>{TICKER_NAME} — APE Distribution: LSTM vs TFT</b>",
    barmode="overlay",
    template="plotly_dark", paper_bgcolor=BG_PAPER,
    height=420, width=1150,
    legend=dict(bgcolor="rgba(13,16,23,0.85)", font=dict(size=11)))
fig_err.show()

# ── G. Final Summary Metrics Table ───────────────────────────────────────────
def plot_comparison_table(lstm_res, tft_res):
    all_rows   = []
    metrics    = ["MAE ($)", "RMSE ($)", "MAPE (%)", "R²", "Dir Acc"]
    for col in TARGET_COLS:
        lr = lstm_res[lstm_res["Target"] == col].iloc[0]
        tr = tft_res[tft_res["Target"] == col].iloc[0]
        for m in metrics:
            all_rows.append([col, m, lr[m], tr[m]])

    headers = ["Target", "Metric", "LSTM Baseline", "TFT Proposed"]
    bg_lstm = hex_to_rgba("#1A2C5E", 0.85)
    bg_tft  = hex_to_rgba("#1A4A2E", 0.85)

    # colour winning column green
    tft_vals, lstm_vals = [], []
    for row in all_rows:
        lstm_vals.append(row[2])
        tft_vals.append(row[3])

    fig_tbl = go.Figure(data=[go.Table(
        columnwidth=[120, 110, 130, 130],
        header=dict(
            values=[f"<b>{h}</b>" for h in headers],
            fill_color=hex_to_rgba("#0C1220", 1.0),
            font=dict(color=["#94A3B8","#94A3B8","royalblue","mediumseagreen"],
                      size=12, family=CHART_FONT),
            align="center", height=36),
        cells=dict(
            values=[[r[0] for r in all_rows],
                    [r[1] for r in all_rows],
                    lstm_vals, tft_vals],
            fill_color=[
                hex_to_rgba("#111828", 0.9),
                hex_to_rgba("#0E1420", 0.9),
                bg_lstm, bg_tft],
            font=dict(
                color=["#94A3B8", "#E2E5ED", "lightblue", "lightgreen"],
                size=11, family=CHART_FONT),
            align="center", height=28),
    )])
    fig_tbl.update_layout(
        title=dict(
            text=(f"<b>{TICKER_NAME} ({TICKER}) — Model Comparison Table</b><br>"
                  f"<span style='font-size:12px;color:#7D8499'>"
                  f"LSTM Baseline vs Temporal Fusion Transformer · Test Set</span>"),
            x=0.02),
        paper_bgcolor=BG_PAPER,
        font=dict(family=CHART_FONT, color=LABEL, size=11),
        height=620, width=780, margin=dict(t=90, b=30, l=22, r=22))
    fig_tbl.show()


plot_comparison_table(lstm_res, tft_res)

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  14. FINAL SUMMARY PRINTOUT                                              ║
# ╚══════════════════════════════════════════════════════════════════════════╝
overall_lstm_mape = np.mean(lstm_mapes)
overall_tft_mape  = np.mean(tft_mapes)

lstm_pass = overall_lstm_mape < 15
tft_pass  = overall_tft_mape  < 10

print("\n" + "=" * 70)
print("  FINAL PROJECT SUMMARY")
print("=" * 70)
print(f"  Stock   : {TICKER_NAME} ({TICKER})")
print(f"  Horizons: {HORIZONS} trading days")
print(f"  Features: {len(FEATURE_COLS)}")
print(f"  Seq Len : {SEQ_LEN} days")
print("=" * 70)
print(f"  {'Model':<30} {'Overall MAPE':>14} {'Target':>10} {'Status':>10}")
print(f"  {'─'*60}")
print(f"  {'LSTM Baseline':<30} {overall_lstm_mape:>13.4f}% {'<15%':>10} "
      f"{'✅ PASSED' if lstm_pass else '❌ FAILED':>10}")
print(f"  {'TFT Proposed':<30} {overall_tft_mape:>13.4f}% {'<10%':>10} "
      f"{'✅ PASSED' if tft_pass else '❌ FAILED':>10}")
print("=" * 70)
avg_imp = (overall_lstm_mape - overall_tft_mape) / overall_lstm_mape * 100
print(f"  TFT improvement over LSTM : {avg_imp:+.2f}%")
print(f"  LSTM training time        : {lstm_time/60:.2f} min")
print(f"  TFT  training time        : {tft_time/60:.2f} min")
print("=" * 70)
print("\n  📌 Directional Accuracy > 55% = tradeable signal")
print("  📌 All outputs saved to:", CHECKPOINT_DIR)
print("=" * 70)
