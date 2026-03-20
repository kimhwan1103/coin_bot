import pandas as pd
import ta
from dataclasses import dataclass


@dataclass
class IndicatorResult:
    """지표 계산 결과"""
    rsi: float
    macd: float
    macd_signal: float
    macd_histogram: float
    bb_upper: float
    bb_middle: float
    bb_lower: float
    bb_pct: float  # 볼린저 밴드 %B
    ema_9: float
    ema_21: float
    ema_50: float
    atr: float
    obv: float
    obv_change: float  # OBV 변화율
    vwap: float
    volume_sma: float
    volume_ratio: float  # 현재 거래량 / 평균 거래량
    price: float


def calculate_indicators(df: pd.DataFrame) -> IndicatorResult:
    """모든 기술적 지표를 한번에 계산"""

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # RSI
    rsi = ta.momentum.RSIIndicator(close, window=14).rsi().iloc[-1]

    # MACD
    macd_ind = ta.trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)
    macd = macd_ind.macd().iloc[-1]
    macd_signal = macd_ind.macd_signal().iloc[-1]
    macd_hist = macd_ind.macd_diff().iloc[-1]

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    bb_upper = bb.bollinger_hband().iloc[-1]
    bb_middle = bb.bollinger_mavg().iloc[-1]
    bb_lower = bb.bollinger_lband().iloc[-1]
    bb_pct = bb.bollinger_pband().iloc[-1]

    # EMA
    ema_9 = ta.trend.EMAIndicator(close, window=9).ema_indicator().iloc[-1]
    ema_21 = ta.trend.EMAIndicator(close, window=21).ema_indicator().iloc[-1]
    ema_50 = ta.trend.EMAIndicator(close, window=50).ema_indicator().iloc[-1]

    # ATR
    atr = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range().iloc[-1]

    # OBV
    obv_series = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
    obv = obv_series.iloc[-1]
    obv_prev = obv_series.iloc[-2] if len(obv_series) > 1 else obv
    obv_change = ((obv - obv_prev) / abs(obv_prev)) * 100 if obv_prev != 0 else 0

    # VWAP (단순 근사)
    typical_price = (high + low + close) / 3
    vwap = (typical_price * volume).cumsum().iloc[-1] / volume.cumsum().iloc[-1]

    # 거래량 비율
    volume_sma = volume.rolling(window=20).mean().iloc[-1]
    volume_ratio = volume.iloc[-1] / volume_sma if volume_sma > 0 else 1.0

    return IndicatorResult(
        rsi=rsi,
        macd=macd,
        macd_signal=macd_signal,
        macd_histogram=macd_hist,
        bb_upper=bb_upper,
        bb_middle=bb_middle,
        bb_lower=bb_lower,
        bb_pct=bb_pct,
        ema_9=ema_9,
        ema_21=ema_21,
        ema_50=ema_50,
        atr=atr,
        obv=obv,
        obv_change=obv_change,
        vwap=vwap,
        volume_sma=volume_sma,
        volume_ratio=volume_ratio,
        price=close.iloc[-1],
    )
