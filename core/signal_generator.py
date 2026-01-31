"""
Kronos BTC 终极预测系统 - 信号生成器
将预测结果转换为可执行的交易信号
"""

import logging
from typing import Dict, Optional
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class TradingSignal:
    """交易信号"""
    direction: str  # 'long', 'short', 'neutral'
    confidence: float  # 0.0 - 1.0
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float  # 建议仓位比例
    timestamp: datetime
    reason: str
    
    def to_dict(self) -> Dict:
        return {
            'direction': self.direction,
            'confidence': self.confidence,
            'entry_price': self.entry_price,
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit,
            'position_size': self.position_size,
            'timestamp': self.timestamp.isoformat(),
            'reason': self.reason
        }


class SignalGenerator:
    """
    信号生成器
    
    将六维融合结果转换为具体的交易信号
    """
    
    def __init__(
        self,
        min_confidence: float = 0.5,
        risk_reward_ratio: float = 2.0,
        default_stop_pct: float = 0.05
    ):
        """
        初始化
        
        Args:
            min_confidence: 最小置信度阈值
            risk_reward_ratio: 风险回报比
            default_stop_pct: 默认止损百分比
        """
        self.min_confidence = min_confidence
        self.risk_reward_ratio = risk_reward_ratio
        self.default_stop_pct = default_stop_pct
    
    def generate(
        self,
        ensemble_result: Dict,
        current_price: float,
        atr: float = None
    ) -> Optional[TradingSignal]:
        """
        生成交易信号
        
        Args:
            ensemble_result: 六维融合结果
            current_price: 当前价格
            atr: ATR (可选，用于动态止损)
            
        Returns:
            TradingSignal 或 None
        """
        direction = ensemble_result.get('direction', 'neutral')
        confidence = ensemble_result.get('confidence', 0)
        
        # 检查置信度
        if confidence < self.min_confidence:
            logger.info(f"置信度 {confidence:.2f} 低于阈值 {self.min_confidence}，不生成信号")
            return None
        
        if direction == 'neutral':
            logger.info("方向为中性，不生成信号")
            return None
        
        # 计算止损
        if atr:
            stop_distance = 2 * atr
        else:
            stop_distance = current_price * self.default_stop_pct
        
        # 根据方向计算价格
        if direction == 'long':
            stop_loss = current_price - stop_distance
            take_profit = current_price + stop_distance * self.risk_reward_ratio
        else:
            stop_loss = current_price + stop_distance
            take_profit = current_price - stop_distance * self.risk_reward_ratio
        
        # 计算仓位
        position_size = self._calculate_position(confidence)
        
        # 生成理由
        reason = self._generate_reason(ensemble_result)
        
        signal = TradingSignal(
            direction=direction,
            confidence=confidence,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            timestamp=datetime.now(),
            reason=reason
        )
        
        logger.info(f"生成信号: {direction} @ {current_price:.2f}, SL: {stop_loss:.2f}, TP: {take_profit:.2f}")
        
        return signal
    
    def _calculate_position(self, confidence: float) -> float:
        """计算建议仓位"""
        # 基础仓位 + 置信度加成
        base_position = 0.1
        max_position = 0.25
        
        position = base_position + (confidence - 0.5) * 0.3
        return max(0.05, min(max_position, position))
    
    def _generate_reason(self, result: Dict) -> str:
        """生成信号理由"""
        reasons = []
        
        # 模型
        models = result.get('components', {}).get('models', {})
        if models.get('agreement', 0) > 0.7:
            reasons.append(f"模型高度一致 ({models.get('vote_detail', '')})")
        
        # 技术
        tech = result.get('components', {}).get('technical', {})
        if abs(tech.get('tech_score', 0)) > 50:
            reasons.append(f"技术指标强信号 (得分: {tech.get('tech_score', 0):.0f})")
        
        # 情绪
        sentiment = result.get('components', {}).get('sentiment', {})
        if sentiment.get('signal') in ['strong_buy', 'strong_sell']:
            reasons.append(f"情绪极端 ({sentiment.get('classification', '')})")
        
        # 多周期
        mtf = result.get('components', {}).get('timeframe', {})
        if mtf.get('confluence', {}).get('type', '').endswith('confluence'):
            reasons.append("多周期共振")
        
        if not reasons:
            reasons.append("综合分析")
        
        return "; ".join(reasons)
    
    def validate_signal(self, signal: TradingSignal, current_price: float) -> bool:
        """
        验证信号有效性
        
        Args:
            signal: 交易信号
            current_price: 当前价格
            
        Returns:
            是否有效
        """
        # 检查价格偏离
        price_diff = abs(current_price - signal.entry_price) / signal.entry_price
        if price_diff > 0.02:  # 价格偏离超过 2%
            logger.warning(f"价格偏离过大: {price_diff:.1%}")
            return False
        
        # 检查时间
        age = (datetime.now() - signal.timestamp).total_seconds()
        if age > 3600:  # 信号超过1小时
            logger.warning(f"信号过期: {age/3600:.1f} 小时")
            return False
        
        return True
