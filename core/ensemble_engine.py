"""
Kronos BTC 终极预测系统 - 六维融合决策引擎
综合四模型 + 技术分析 + 情绪 + 链上 + 多周期 + 自适应权重
"""

import logging
from typing import Dict, Optional
from datetime import datetime

import numpy as np
import pandas as pd

from .kronos_predictor import KronosPredictor
from .chronos_predictor import ChronosPredictor
from .linear_predictors import LinearEnsemble
from .adaptive_weights import AdaptiveWeightManager

logger = logging.getLogger(__name__)


class UltimateEnsembleEngine:
    """
    六维融合决策引擎
    
    融合维度:
    1. 四模型预测 (Kronos + Chronos + DLinear + NLinear)
    2. 技术指标 (RSI, MACD, BB, ATR)
    3. 情绪分析 (恐惧贪婪指数)
    4. 链上数据 (交易所流入流出)
    5. 多周期分析 (1h/4h/1d 共振)
    6. 自适应权重 (根据历史表现调整)
    """
    
    def __init__(self, config: Dict = None):
        """
        初始化
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # 初始化各组件
        self._init_components()
        
        logger.info("六维融合引擎初始化完成")
    
    def _init_components(self):
        """初始化各组件"""
        # 四个预测模型
        self.kronos = KronosPredictor()
        self.chronos = ChronosPredictor()
        self.linear = LinearEnsemble()
        
        # 技术分析器
        from indicators import TechnicalAnalyzer
        self.tech_analyzer = TechnicalAnalyzer()
        
        # 情绪分析
        from sentiment import FearGreedIndex, ExchangeFlowTracker
        self.fear_greed = FearGreedIndex()
        self.exchange_flow = ExchangeFlowTracker()
        
        # 多周期分析
        from timeframe import MultiTimeframeAnalyzer
        self.mtf_analyzer = MultiTimeframeAnalyzer()
        
        # 自适应权重
        self.weight_manager = AdaptiveWeightManager()
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        multi_tf_data: Dict[str, pd.DataFrame] = None,
        pred_len: int = 24
    ) -> Dict:
        """
        生成综合交易信号
        
        Args:
            df: 主要数据 (通常是 1h)
            multi_tf_data: 多周期数据字典
            pred_len: 预测长度
            
        Returns:
            综合信号字典
        """
        logger.info("开始六维融合分析...")
        
        components = {}
        scores = {}
        
        # 1. 四模型预测
        model_result = self._get_model_predictions(df, pred_len)
        components['models'] = model_result
        scores['models'] = model_result['score']
        
        # 2. 技术分析
        tech_result = self.tech_analyzer.analyze(df)
        components['technical'] = tech_result
        scores['technical'] = tech_result['tech_score'] / 100
        
        # 3. 情绪分析
        sentiment_result = self.fear_greed.get_current()
        components['sentiment'] = sentiment_result
        scores['sentiment'] = sentiment_result['score']
        
        # 4. 链上数据
        onchain_result = self.exchange_flow.get_netflow()
        components['onchain'] = onchain_result
        scores['onchain'] = onchain_result['score']
        
        # 5. 多周期分析
        if multi_tf_data:
            mtf_result = self.mtf_analyzer.analyze(multi_tf_data)
        else:
            mtf_result = self.mtf_analyzer.analyze()
        components['timeframe'] = mtf_result
        scores['timeframe'] = mtf_result['score']
        
        # 6. 获取自适应权重
        # 检测市场状态
        market_regime = self.weight_manager.detect_market_regime(df)
        weights = self.weight_manager.adjust_weights_for_regime(market_regime)
        
        # 计算加权综合得分
        final_score = sum(
            weights.get(k, 0) * v
            for k, v in scores.items()
        )
        
        # 确定方向和置信度
        if final_score > 0.25:
            direction = 'long'
            confidence = min(final_score * 1.5, 0.95)
        elif final_score < -0.25:
            direction = 'short'
            confidence = min(abs(final_score) * 1.5, 0.95)
        else:
            direction = 'neutral'
            confidence = 0.3 + abs(final_score)
        
        # 构建结果
        result = {
            'direction': direction,
            'confidence': confidence,
            'score': final_score,
            'timestamp': datetime.now().isoformat(),
            'market_regime': market_regime,
            'weights': weights,
            'components': components,
            'scores': scores,
            'recommendation': self._generate_recommendation(direction, confidence, components)
        }
        
        logger.info(f"信号生成完成: {direction} (置信度: {confidence:.2f}, 得分: {final_score:.3f})")
        
        return result
    
    def _get_model_predictions(self, df: pd.DataFrame, pred_len: int) -> Dict:
        """获取四模型预测"""
        predictions = {}
        directions = []
        confidences = []
        
        # Kronos
        try:
            kronos_pred = self.kronos.predict(df, pred_len)
            predictions['kronos'] = kronos_pred
            directions.append(kronos_pred['direction'])
            confidences.append(kronos_pred['confidence'])
        except Exception as e:
            logger.warning(f"Kronos 预测失败: {e}")
        
        # Chronos
        try:
            chronos_pred = self.chronos.predict(df['close'], pred_len)
            predictions['chronos'] = chronos_pred
            directions.append(chronos_pred['direction'])
            confidences.append(chronos_pred['confidence'])
        except Exception as e:
            logger.warning(f"Chronos 预测失败: {e}")
        
        # Linear Ensemble
        try:
            linear_pred = self.linear.predict(df)
            predictions['linear'] = linear_pred
            directions.append(linear_pred['direction'])
            confidences.append(linear_pred['confidence'])
        except Exception as e:
            logger.warning(f"Linear 预测失败: {e}")
        
        # 投票
        if not directions:
            return {
                'direction': 'neutral',
                'confidence': 0.3,
                'score': 0,
                'predictions': predictions,
                'agreement': 0
            }
        
        # 计算一致性
        long_count = sum(1 for d in directions if d == 'long')
        short_count = sum(1 for d in directions if d == 'short')
        total = len(directions)
        
        if long_count > short_count:
            direction = 'long'
            agreement = long_count / total
        elif short_count > long_count:
            direction = 'short'
            agreement = short_count / total
        else:
            direction = 'neutral'
            agreement = 0.5
        
        avg_confidence = np.mean(confidences) if confidences else 0.5
        score = (long_count - short_count) / total * avg_confidence
        
        return {
            'direction': direction,
            'confidence': avg_confidence * agreement,
            'score': score,
            'predictions': predictions,
            'agreement': agreement,
            'vote_detail': f"{long_count}看涨 / {short_count}看跌 / {total - long_count - short_count}中性"
        }
    
    def _generate_recommendation(
        self,
        direction: str,
        confidence: float,
        components: Dict
    ) -> str:
        """生成交易建议"""
        if direction == 'long':
            if confidence > 0.7:
                action = "强烈建议做多"
            elif confidence > 0.5:
                action = "建议做多"
            else:
                action = "轻仓做多"
        elif direction == 'short':
            if confidence > 0.7:
                action = "强烈建议做空"
            elif confidence > 0.5:
                action = "建议做空"
            else:
                action = "轻仓做空"
        else:
            action = "建议观望"
        
        # 添加风险提示
        fg = components.get('sentiment', {})
        if fg.get('value', 50) < 25:
            risk_note = " (注意: 市场极度恐惧)"
        elif fg.get('value', 50) > 75:
            risk_note = " (注意: 市场极度贪婪)"
        else:
            risk_note = ""
        
        return action + risk_note
    
    def quick_predict(self, df: pd.DataFrame) -> Dict:
        """
        快速预测 (仅使用模型，跳过外部API)
        
        Args:
            df: OHLCV 数据
            
        Returns:
            预测结果
        """
        logger.info("执行快速预测...")
        
        # 只使用模型预测和技术分析
        model_result = self._get_model_predictions(df, 24)
        tech_result = self.tech_analyzer.analyze(df)
        
        # 简单融合
        model_score = model_result['score']
        tech_score = tech_result['tech_score'] / 100
        
        final_score = 0.6 * model_score + 0.4 * tech_score
        
        if final_score > 0.2:
            direction = 'long'
        elif final_score < -0.2:
            direction = 'short'
        else:
            direction = 'neutral'
        
        return {
            'direction': direction,
            'confidence': abs(final_score) + 0.3,
            'score': final_score,
            'models': model_result,
            'technical': tech_result
        }
    
    def unload_models(self):
        """卸载所有模型释放内存"""
        self.kronos.unload_model()
        self.chronos.unload_model()
        logger.info("所有模型已卸载")
