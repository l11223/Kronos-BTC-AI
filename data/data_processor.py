"""
Kronos BTC 终极预测系统 - 数据预处理器
添加技术指标和时间特征
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataProcessor:
    """数据预处理器"""
    
    def __init__(self):
        self.feature_cols = ['open', 'high', 'low', 'close', 'volume', 'amount']
        self.time_cols = ['minute', 'hour', 'weekday', 'day', 'month']
    
    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        完整数据处理流程
        
        Args:
            df: 原始数据
            
        Returns:
            处理后的数据
        """
        df = df.copy()
        
        # 确保时间格式
        if 'timestamps' in df.columns:
            df['timestamps'] = pd.to_datetime(df['timestamps'])
            df = df.sort_values('timestamps').reset_index(drop=True)
        
        # 填充缺失值
        df = self._fill_missing(df)
        
        # 添加时间特征
        df = self._add_time_features(df)
        
        # 添加技术指标
        df = self._add_indicators(df)
        
        return df
    
    def _fill_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """填充缺失值"""
        for col in self.feature_cols:
            if col in df.columns:
                df[col] = df[col].ffill().bfill().fillna(0)
        return df
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加时间特征"""
        if 'timestamps' not in df.columns:
            return df
        
        df['minute'] = df['timestamps'].dt.minute
        df['hour'] = df['timestamps'].dt.hour
        df['weekday'] = df['timestamps'].dt.weekday
        df['day'] = df['timestamps'].dt.day
        df['month'] = df['timestamps'].dt.month
        
        # 周期性编码
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        return df
    
    def _add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加技术指标"""
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']
        
        # 移动平均
        df['sma_7'] = close.rolling(7).mean()
        df['sma_25'] = close.rolling(25).mean()
        df['sma_99'] = close.rolling(99).mean()
        
        # EMA
        df['ema_12'] = close.ewm(span=12, adjust=False).mean()
        df['ema_26'] = close.ewm(span=26, adjust=False).mean()
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # RSI
        df['rsi_14'] = self._calc_rsi(close, 14)
        
        # 布林带
        df['bb_mid'] = df['sma_25']
        bb_std = close.rolling(25).std()
        df['bb_upper'] = df['bb_mid'] + 2 * bb_std
        df['bb_lower'] = df['bb_mid'] - 2 * bb_std
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid']
        
        # ATR
        df['atr_14'] = self._calc_atr(high, low, close, 14)
        
        # 成交量
        df['volume_sma'] = volume.rolling(20).mean()
        df['volume_ratio'] = volume / (df['volume_sma'] + 1e-8)
        
        # 收益率
        df['returns'] = close.pct_change()
        df['log_returns'] = np.log(close / close.shift(1))
        
        # 波动率
        df['volatility'] = df['returns'].rolling(20).std()
        
        # 填充 NaN
        df = df.bfill().fillna(0)
        
        return df
    
    def _calc_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """计算RSI"""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))
    
    def _calc_atr(
        self,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """计算ATR"""
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(period).mean()
    
    def normalize_for_model(
        self,
        df: pd.DataFrame,
        lookback: int = 168,
        clip: float = 5.0
    ) -> tuple:
        """
        为模型准备归一化数据
        
        Args:
            df: 处理后的数据
            lookback: 回望窗口
            clip: 裁剪范围
            
        Returns:
            (normalized_data, mean, std)
        """
        data = df[self.feature_cols].values.astype(np.float32)
        
        # 滚动归一化
        mean = np.mean(data[-lookback:], axis=0)
        std = np.std(data[-lookback:], axis=0) + 1e-5
        
        normalized = (data - mean) / std
        normalized = np.clip(normalized, -clip, clip)
        
        return normalized, mean, std
    
    def denormalize(
        self,
        data: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray
    ) -> np.ndarray:
        """反归一化"""
        return data * std + mean
