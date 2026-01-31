"""
Kronos BTC 终极预测系统 - 多周期分析器
1h/4h/1d 三维分析，多周期共振检测
"""

import logging
from typing import Dict, List
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MultiTimeframeAnalyzer:
    """
    多周期分析器
    
    分析 1h, 4h, 1d 三个时间周期
    检测多周期共振，提高信号可靠性
    """
    
    TIMEFRAMES = ['1h', '4h', '1d']
    
    def __init__(self, data_dir: str = './data/cache'):
        """
        初始化
        
        Args:
            data_dir: 数据目录
        """
        self.data_dir = Path(data_dir)
        self.data = {}
    
    def load_data(self):
        """加载各周期数据"""
        for tf in self.TIMEFRAMES:
            filepath = self.data_dir / f"BTC_USDT_{tf}.csv"
            if filepath.exists():
                df = pd.read_csv(filepath)
                df['timestamps'] = pd.to_datetime(df['timestamps'])
                self.data[tf] = df
                logger.info(f"加载 {tf} 数据: {len(df)} 条")
            else:
                logger.warning(f"数据文件不存在: {filepath}")
    
    def analyze(self, data_dict: Dict[str, pd.DataFrame] = None) -> Dict:
        """
        多周期分析
        
        Args:
            data_dict: 各周期数据字典 (可选，否则使用已加载的数据)
            
        Returns:
            分析结果
        """
        if data_dict:
            self.data = data_dict
        
        if not self.data:
            self.load_data()
        
        if not self.data:
            logger.warning("无可用数据，返回中性信号")
            return self._neutral_result()
        
        # 分析各周期
        signals = {}
        for tf in self.TIMEFRAMES:
            if tf in self.data:
                signals[tf] = self._analyze_timeframe(self.data[tf], tf)
            else:
                signals[tf] = {'trend': 'unknown', 'strength': 0}
        
        # 检测共振
        confluence = self._detect_confluence(signals)
        
        # 计算综合信号
        final = self._calculate_final_signal(signals, confluence)
        
        return {
            'signals': signals,
            'confluence': confluence,
            'direction': final['direction'],
            'confidence': final['confidence'],
            'score': final['score']
        }
    
    def _analyze_timeframe(self, df: pd.DataFrame, timeframe: str) -> Dict:
        """分析单个周期"""
        if len(df) < 50:
            return {'trend': 'unknown', 'strength': 0, 'details': {}}
        
        close = df['close']
        
        # 计算均线
        sma_20 = close.rolling(20).mean()
        sma_50 = close.rolling(50).mean()
        
        current_close = close.iloc[-1]
        current_sma_20 = sma_20.iloc[-1]
        current_sma_50 = sma_50.iloc[-1]
        
        # 判断趋势
        if current_close > current_sma_20 > current_sma_50:
            trend = 'up'
            strength = min((current_close / current_sma_20 - 1) * 50 + 50, 100)
        elif current_close > current_sma_20:
            trend = 'up'
            strength = min((current_close / current_sma_20 - 1) * 30 + 30, 60)
        elif current_close < current_sma_20 < current_sma_50:
            trend = 'down'
            strength = min((1 - current_close / current_sma_20) * 50 + 50, 100)
        elif current_close < current_sma_20:
            trend = 'down'
            strength = min((1 - current_close / current_sma_20) * 30 + 30, 60)
        else:
            trend = 'sideways'
            strength = 20
        
        # 计算动量
        momentum = (close.iloc[-1] / close.iloc[-20] - 1) * 100 if len(close) >= 20 else 0
        
        # 寻找支撑阻力
        recent_low = df['low'].tail(50).min()
        recent_high = df['high'].tail(50).max()
        
        return {
            'trend': trend,
            'strength': strength,
            'momentum': momentum,
            'support': recent_low,
            'resistance': recent_high,
            'sma_20': current_sma_20,
            'sma_50': current_sma_50,
            'close': current_close
        }
    
    def _detect_confluence(self, signals: Dict) -> Dict:
        """检测多周期共振"""
        trends = []
        strengths = []
        
        for tf in self.TIMEFRAMES:
            if tf in signals and signals[tf]['trend'] != 'unknown':
                trends.append(signals[tf]['trend'])
                strengths.append(signals[tf].get('strength', 0))
        
        if not trends:
            return {'type': 'no_data', 'strength': 0, 'agreement': 0}
        
        # 计算一致性
        up_count = sum(1 for t in trends if t == 'up')
        down_count = sum(1 for t in trends if t == 'down')
        total = len(trends)
        
        if up_count == total:
            return {
                'type': 'bullish_confluence',
                'strength': np.mean(strengths),
                'agreement': 1.0,
                'description': '三周期看涨共振'
            }
        elif down_count == total:
            return {
                'type': 'bearish_confluence',
                'strength': np.mean(strengths),
                'agreement': 1.0,
                'description': '三周期看跌共振'
            }
        elif up_count >= 2:
            return {
                'type': 'partial_bullish',
                'strength': np.mean(strengths) * 0.7,
                'agreement': up_count / total,
                'description': f'{up_count}/{total} 周期看涨'
            }
        elif down_count >= 2:
            return {
                'type': 'partial_bearish',
                'strength': np.mean(strengths) * 0.7,
                'agreement': down_count / total,
                'description': f'{down_count}/{total} 周期看跌'
            }
        else:
            return {
                'type': 'mixed',
                'strength': np.mean(strengths) * 0.3,
                'agreement': max(up_count, down_count) / total,
                'description': '周期信号混合'
            }
    
    def _calculate_final_signal(self, signals: Dict, confluence: Dict) -> Dict:
        """计算最终信号"""
        conf_type = confluence['type']
        agreement = confluence['agreement']
        strength = confluence['strength']
        
        if conf_type == 'bullish_confluence':
            direction = 'long'
            confidence = min(0.6 + agreement * 0.3, 0.95)
            score = strength / 100 * confidence
        elif conf_type == 'bearish_confluence':
            direction = 'short'
            confidence = min(0.6 + agreement * 0.3, 0.95)
            score = -strength / 100 * confidence
        elif conf_type == 'partial_bullish':
            direction = 'long'
            confidence = min(0.4 + agreement * 0.3, 0.75)
            score = strength / 100 * confidence * 0.7
        elif conf_type == 'partial_bearish':
            direction = 'short'
            confidence = min(0.4 + agreement * 0.3, 0.75)
            score = -strength / 100 * confidence * 0.7
        else:
            direction = 'neutral'
            confidence = 0.3
            score = 0
        
        return {
            'direction': direction,
            'confidence': confidence,
            'score': score
        }
    
    def _neutral_result(self) -> Dict:
        """返回中性结果"""
        return {
            'signals': {},
            'confluence': {'type': 'no_data', 'strength': 0, 'agreement': 0},
            'direction': 'neutral',
            'confidence': 0.3,
            'score': 0
        }
