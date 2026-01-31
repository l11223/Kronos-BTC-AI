"""
Kronos BTC 终极预测系统 - 技术分析器
RSI, MACD, 布林带, ATR, 成交量分析
"""

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class TechnicalAnalyzer:
    """
    技术分析器
    
    计算各种技术指标并生成综合技术得分
    """
    
    def __init__(
        self,
        rsi_period: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        bb_period: int = 20,
        bb_std: float = 2.0,
        atr_period: int = 14
    ):
        """
        初始化参数
        """
        self.rsi_period = rsi_period
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.atr_period = atr_period
    
    def analyze(self, df: pd.DataFrame) -> Dict:
        """
        综合技术分析
        
        Args:
            df: OHLCV 数据
            
        Returns:
            分析结果字典
        """
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume'] if 'volume' in df.columns else pd.Series([0] * len(df))
        
        # 计算各指标
        rsi = self._calc_rsi(close, self.rsi_period)
        macd, macd_signal, macd_hist = self._calc_macd(close)
        bb_upper, bb_mid, bb_lower = self._calc_bollinger(close)
        atr = self._calc_atr(high, low, close)
        obv = self._calc_obv(close, volume)
        
        # 最新值
        current_rsi = rsi.iloc[-1]
        current_macd_hist = macd_hist.iloc[-1]
        current_close = close.iloc[-1]
        current_bb_upper = bb_upper.iloc[-1]
        current_bb_lower = bb_lower.iloc[-1]
        current_bb_mid = bb_mid.iloc[-1]
        
        # 计算各指标信号
        signals = {}
        
        # RSI 信号
        if current_rsi < 30:
            signals['rsi'] = {'signal': 'oversold', 'score': 50}
        elif current_rsi > 70:
            signals['rsi'] = {'signal': 'overbought', 'score': -50}
        elif current_rsi < 45:
            signals['rsi'] = {'signal': 'weak_oversold', 'score': 25}
        elif current_rsi > 55:
            signals['rsi'] = {'signal': 'weak_overbought', 'score': -25}
        else:
            signals['rsi'] = {'signal': 'neutral', 'score': 0}
        
        # MACD 信号
        prev_macd_hist = macd_hist.iloc[-2] if len(macd_hist) > 1 else 0
        if current_macd_hist > 0 and prev_macd_hist <= 0:
            signals['macd'] = {'signal': 'golden_cross', 'score': 40}
        elif current_macd_hist < 0 and prev_macd_hist >= 0:
            signals['macd'] = {'signal': 'death_cross', 'score': -40}
        elif current_macd_hist > 0:
            signals['macd'] = {'signal': 'bullish', 'score': 20}
        elif current_macd_hist < 0:
            signals['macd'] = {'signal': 'bearish', 'score': -20}
        else:
            signals['macd'] = {'signal': 'neutral', 'score': 0}
        
        # 布林带信号
        bb_position = (current_close - current_bb_lower) / (current_bb_upper - current_bb_lower + 1e-10)
        if current_close < current_bb_lower:
            signals['bb'] = {'signal': 'below_lower', 'score': 40}
        elif current_close > current_bb_upper:
            signals['bb'] = {'signal': 'above_upper', 'score': -40}
        elif bb_position < 0.3:
            signals['bb'] = {'signal': 'near_lower', 'score': 20}
        elif bb_position > 0.7:
            signals['bb'] = {'signal': 'near_upper', 'score': -20}
        else:
            signals['bb'] = {'signal': 'middle', 'score': 0}
        
        # 成交量信号
        vol_ma = volume.rolling(20).mean().iloc[-1]
        current_vol = volume.iloc[-1]
        vol_ratio = current_vol / (vol_ma + 1e-10)
        
        if vol_ratio > 2:
            signals['volume'] = {'signal': 'very_high', 'score': 0, 'note': '高成交量，关注突破'}
        elif vol_ratio > 1.5:
            signals['volume'] = {'signal': 'high', 'score': 0}
        elif vol_ratio < 0.5:
            signals['volume'] = {'signal': 'low', 'score': 0}
        else:
            signals['volume'] = {'signal': 'normal', 'score': 0}
        
        # 趋势信号 (价格相对均线)
        sma_20 = close.rolling(20).mean().iloc[-1]
        sma_50 = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else sma_20
        
        if current_close > sma_20 > sma_50:
            signals['trend'] = {'signal': 'strong_uptrend', 'score': 30}
        elif current_close > sma_20:
            signals['trend'] = {'signal': 'uptrend', 'score': 15}
        elif current_close < sma_20 < sma_50:
            signals['trend'] = {'signal': 'strong_downtrend', 'score': -30}
        elif current_close < sma_20:
            signals['trend'] = {'signal': 'downtrend', 'score': -15}
        else:
            signals['trend'] = {'signal': 'neutral', 'score': 0}
        
        # 计算综合技术得分 (-100 到 +100)
        tech_score = sum(s['score'] for s in signals.values())
        tech_score = max(-100, min(100, tech_score))
        
        # 确定方向
        if tech_score > 30:
            direction = 'long'
            confidence = min(tech_score / 100, 1.0)
        elif tech_score < -30:
            direction = 'short'
            confidence = min(abs(tech_score) / 100, 1.0)
        else:
            direction = 'neutral'
            confidence = 0.3
        
        return {
            'direction': direction,
            'confidence': confidence,
            'tech_score': tech_score,
            'signals': signals,
            # 顶层快捷访问 (兼容性)
            'rsi': float(current_rsi),
            'macd': float(current_macd_hist),
            'bb_position': float(bb_position),
            'atr': float(atr.iloc[-1]),
            'volume_ratio': float(vol_ratio),
            # 完整指标
            'indicators': {
                'rsi': float(current_rsi),
                'macd': float(current_macd_hist),
                'bb_position': float(bb_position),
                'atr': float(atr.iloc[-1]),
                'volume_ratio': float(vol_ratio),
                'sma_20': float(sma_20),
                'sma_50': float(sma_50)
            }
        }
    
    def _calc_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """计算 RSI"""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))
    
    def _calc_macd(self, prices: pd.Series):
        """计算 MACD"""
        ema_fast = prices.ewm(span=self.macd_fast, adjust=False).mean()
        ema_slow = prices.ewm(span=self.macd_slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal = macd.ewm(span=self.macd_signal, adjust=False).mean()
        hist = macd - signal
        return macd, signal, hist
    
    def _calc_bollinger(self, prices: pd.Series):
        """计算布林带"""
        mid = prices.rolling(self.bb_period).mean()
        std = prices.rolling(self.bb_period).std()
        upper = mid + self.bb_std * std
        lower = mid - self.bb_std * std
        return upper, mid, lower
    
    def _calc_atr(self, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
        """计算 ATR"""
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(self.atr_period).mean()
    
    def _calc_obv(self, close: pd.Series, volume: pd.Series) -> pd.Series:
        """计算 OBV"""
        obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
        return obv
