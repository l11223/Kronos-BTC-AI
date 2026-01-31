"""
Kronos BTC 终极预测系统 - 自适应权重管理器
根据历史表现和市场状态动态调整各模块权重
"""

import logging
from typing import Dict, List, Optional
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class AdaptiveWeightManager:
    """
    自适应权重管理器
    
    功能:
    - 追踪各模型/模块的历史准确率
    - 根据表现动态调整权重
    - 检测市场状态 (趋势/震荡)
    - 根据市场状态调整策略
    """
    
    # 默认权重
    DEFAULT_WEIGHTS = {
        'models': 0.35,      # 四模型融合
        'technical': 0.20,   # 技术指标
        'sentiment': 0.15,   # 情绪
        'onchain': 0.10,     # 链上数据
        'timeframe': 0.20    # 多周期
    }
    
    def __init__(
        self,
        lookback_days: int = 30,
        min_samples: int = 10,
        adaptation_rate: float = 0.1
    ):
        """
        初始化
        
        Args:
            lookback_days: 回溯天数
            min_samples: 最小样本数 (少于此数使用默认权重)
            adaptation_rate: 权重调整速率
        """
        self.lookback_days = lookback_days
        self.min_samples = min_samples
        self.adaptation_rate = adaptation_rate
        
        # 性能记录
        self.performance_history = defaultdict(list)
        self.prediction_records = []
        
        # 当前权重
        self.weights = self.DEFAULT_WEIGHTS.copy()
        
        # 市场状态
        self.market_regime = 'unknown'
    
    def record_prediction(
        self,
        predictions: Dict[str, Dict],
        actual_direction: str,
        timestamp: datetime = None
    ):
        """
        记录预测结果
        
        Args:
            predictions: 各模块的预测 {module_name: {direction, confidence}}
            actual_direction: 实际方向 ('up', 'down', 'sideways')
            timestamp: 时间戳
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        record = {
            'timestamp': timestamp,
            'predictions': predictions,
            'actual': actual_direction
        }
        self.prediction_records.append(record)
        
        # 更新各模块准确率
        for module_name, pred in predictions.items():
            pred_direction = pred.get('direction', 'neutral')
            
            # 判断是否正确
            correct = self._is_correct(pred_direction, actual_direction)
            
            self.performance_history[module_name].append({
                'timestamp': timestamp,
                'correct': correct,
                'confidence': pred.get('confidence', 0.5)
            })
        
        # 清理过期记录
        self._cleanup_old_records()
    
    def _is_correct(self, predicted: str, actual: str) -> bool:
        """判断预测是否正确"""
        # 简化判断
        if predicted == 'long' and actual == 'up':
            return True
        if predicted == 'short' and actual == 'down':
            return True
        if predicted == 'neutral' and actual == 'sideways':
            return True
        return False
    
    def _cleanup_old_records(self):
        """清理过期记录"""
        cutoff = datetime.now() - timedelta(days=self.lookback_days)
        
        # 清理预测记录
        self.prediction_records = [
            r for r in self.prediction_records
            if r['timestamp'] > cutoff
        ]
        
        # 清理性能历史
        for module in self.performance_history:
            self.performance_history[module] = [
                h for h in self.performance_history[module]
                if h['timestamp'] > cutoff
            ]
    
    def update_weights(self) -> Dict[str, float]:
        """
        更新权重
        
        Returns:
            新权重字典
        """
        accuracies = {}
        
        for module, history in self.performance_history.items():
            if len(history) >= self.min_samples:
                correct_count = sum(1 for h in history if h['correct'])
                accuracies[module] = correct_count / len(history)
            else:
                # 样本不足，使用默认值
                accuracies[module] = 0.5
        
        if not accuracies:
            return self.weights
        
        # 计算加权准确率
        total_accuracy = sum(accuracies.values())
        if total_accuracy == 0:
            return self.weights
        
        # 更新权重 (渐进式调整)
        for module in self.weights:
            if module in accuracies:
                target_weight = accuracies[module] / total_accuracy
                current_weight = self.weights[module]
                
                # 渐进调整
                new_weight = current_weight + self.adaptation_rate * (target_weight - current_weight)
                self.weights[module] = max(0.05, min(0.5, new_weight))  # 限制范围
        
        # 归一化
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}
        
        logger.info(f"权重更新: {self.weights}")
        
        return self.weights
    
    def get_weights(self) -> Dict[str, float]:
        """获取当前权重"""
        return self.weights.copy()
    
    def detect_market_regime(self, df: pd.DataFrame) -> str:
        """
        检测市场状态
        
        Args:
            df: OHLCV 数据
            
        Returns:
            'trending' 或 'ranging'
        """
        if len(df) < 30:
            return 'unknown'
        
        close = df['close']
        high = df['high']
        low = df['low']
        
        # 计算 ADX (趋势强度)
        adx = self._calc_adx(high, low, close)
        current_adx = adx.iloc[-1] if not np.isnan(adx.iloc[-1]) else 20
        
        # 计算波动率
        returns = close.pct_change()
        volatility = returns.rolling(20).std().iloc[-1]
        
        # 判断
        if current_adx > 25:
            self.market_regime = 'trending'
        elif current_adx < 20:
            self.market_regime = 'ranging'
        else:
            self.market_regime = 'transitioning'
        
        logger.debug(f"市场状态: {self.market_regime}, ADX: {current_adx:.1f}")
        
        return self.market_regime
    
    def _calc_adx(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """计算 ADX"""
        # True Range
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(period).mean()
        
        # Directional Movement
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low
        
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
        
        plus_di = 100 * pd.Series(plus_dm).rolling(period).mean() / atr
        minus_di = 100 * pd.Series(minus_dm).rolling(period).mean() / atr
        
        # ADX
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(period).mean()
        
        return adx
    
    def adjust_weights_for_regime(self, regime: str = None) -> Dict[str, float]:
        """
        根据市场状态调整权重
        
        Args:
            regime: 市场状态 (可选，否则使用检测的状态)
            
        Returns:
            调整后的权重
        """
        if regime is None:
            regime = self.market_regime
        
        adjusted = self.weights.copy()
        
        if regime == 'trending':
            # 趋势市：提高模型和多周期权重
            adjusted['models'] *= 1.2
            adjusted['timeframe'] *= 1.2
            adjusted['technical'] *= 0.8
        elif regime == 'ranging':
            # 震荡市：提高技术指标权重
            adjusted['technical'] *= 1.3
            adjusted['models'] *= 0.9
            adjusted['timeframe'] *= 0.9
        
        # 归一化
        total = sum(adjusted.values())
        return {k: v / total for k, v in adjusted.items()}
    
    def get_module_stats(self) -> Dict:
        """获取各模块统计信息"""
        stats = {}
        
        for module, history in self.performance_history.items():
            if history:
                correct_count = sum(1 for h in history if h['correct'])
                stats[module] = {
                    'samples': len(history),
                    'accuracy': correct_count / len(history) if history else 0,
                    'avg_confidence': np.mean([h['confidence'] for h in history]) if history else 0,
                    'weight': self.weights.get(module, 0)
                }
        
        return stats
