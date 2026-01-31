"""
Kronos BTC 终极预测系统 - Chronos 预测器
Amazon Chronos-Bolt 概率预测，提供置信区间
"""

import logging
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from chronos import BaseChronosPipeline
    HAS_CHRONOS = True
except ImportError:
    HAS_CHRONOS = False
    logger.warning("chronos-forecasting 未安装，Chronos 预测不可用")


class ChronosPredictor:
    """
    Chronos 概率预测器
    
    特点:
    - 零样本时序预测
    - 提供概率分布 (分位数预测)
    - 不确定性量化
    - 内存高效 (Bolt 版本比原版快 250x)
    """
    
    MODEL_ID = "amazon/chronos-bolt-small"
    
    def __init__(
        self,
        model_id: str = None,
        device: str = "auto",
        context_length: int = 512
    ):
        """
        初始化 Chronos 预测器
        
        Args:
            model_id: 模型 ID (默认 chronos-bolt-small)
            device: 设备
            context_length: 上下文长度
        """
        self.model_id = model_id or self.MODEL_ID
        self.device = self._get_device(device)
        self.context_length = context_length
        
        self.pipeline = None
        self._loaded = False
    
    def _get_device(self, device: str) -> str:
        """获取设备"""
        if device != "auto":
            return device
        
        if HAS_TORCH:
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
        return "cpu"
    
    def load_model(self):
        """加载模型"""
        if self._loaded:
            return
        
        if not HAS_CHRONOS:
            logger.warning("Chronos 不可用，将使用模拟预测")
            self._loaded = True
            return
        
        logger.info(f"加载 Chronos 模型: {self.model_id}")
        
        try:
            self.pipeline = BaseChronosPipeline.from_pretrained(
                self.model_id,
                device_map=self.device if self.device == "cuda" else None,
                torch_dtype=torch.float32
            )
            
            if self.device != "cuda":
                self.pipeline = self.pipeline.to(self.device)
            
            self._loaded = True
            logger.info(f"Chronos 模型加载成功，设备: {self.device}")
            
        except Exception as e:
            logger.error(f"Chronos 加载失败: {e}")
            self._loaded = True  # 使用模拟
    
    def predict(
        self,
        prices: Union[pd.Series, np.ndarray, list],
        pred_len: int = 24,
        num_samples: int = 20
    ) -> Dict:
        """
        预测未来价格分布
        
        Args:
            prices: 历史价格序列 (仅需 close)
            pred_len: 预测长度
            num_samples: 采样次数 (用于概率分布)
            
        Returns:
            预测结果字典，包含分位数
        """
        self.load_model()
        
        # 转换为 numpy
        if isinstance(prices, pd.Series):
            prices_np = prices.values
        elif isinstance(prices, list):
            prices_np = np.array(prices)
        else:
            prices_np = prices
        
        # 截取上下文
        if len(prices_np) > self.context_length:
            prices_np = prices_np[-self.context_length:]
        
        if self.pipeline is None:
            return self._mock_predict(prices_np, pred_len)
        
        try:
            # 转换为 tensor
            context = torch.tensor(prices_np, dtype=torch.float32).unsqueeze(0)
            
            # 预测
            # Chronos-Bolt 输出分位数: [batch, num_quantiles, pred_len]
            forecast = self.pipeline.predict(
                context=context,
                prediction_length=pred_len
            )
            
            # 提取分位数
            # Chronos-Bolt 默认输出 9 个分位数: 0.1, 0.2, ..., 0.9
            forecast_np = forecast[0].cpu().numpy()
            
            # 提取关键分位数
            low = forecast_np[0]   # 10% 分位
            mid = forecast_np[4]   # 50% 分位 (中位数)
            high = forecast_np[8]  # 90% 分位
            
            # 计算方向和置信度
            last_price = prices_np[-1]
            pred_mid = mid[-1]
            uncertainty = (high[-1] - low[-1]) / last_price
            
            if pred_mid > last_price * 1.005:
                direction = 'long'
                confidence = min((pred_mid / last_price - 1) * 20, 1.0)
            elif pred_mid < last_price * 0.995:
                direction = 'short'
                confidence = min((1 - pred_mid / last_price) * 20, 1.0)
            else:
                direction = 'neutral'
                confidence = 0.3
            
            # 根据不确定性调整置信度
            confidence = confidence * (1 - min(uncertainty, 0.5))
            
            return {
                'direction': direction,
                'confidence': confidence,
                'low': low,
                'mid': mid,
                'high': high,
                'uncertainty': uncertainty,
                'last_price': last_price,
                'pred_price': pred_mid,
                'change_pct': (pred_mid - last_price) / last_price * 100,
                'model': 'chronos'
            }
            
        except Exception as e:
            logger.error(f"Chronos 预测失败: {e}")
            return self._mock_predict(prices_np, pred_len)
    
    def _mock_predict(self, prices: np.ndarray, pred_len: int) -> Dict:
        """模拟预测"""
        logger.info("使用模拟 Chronos 预测")
        
        last_price = prices[-1]
        
        # 计算简单趋势
        if len(prices) > 20:
            trend = (prices[-1] / prices[-20] - 1) / 20
        else:
            trend = 0
        
        np.random.seed(int(last_price) % 1000 + 1)
        
        # 生成预测中位数
        mid = last_price * np.cumprod(1 + trend + np.random.randn(pred_len) * 0.005)
        
        # 生成置信区间
        spread = last_price * 0.02 * np.sqrt(np.arange(1, pred_len + 1))
        low = mid - spread
        high = mid + spread
        
        pred_mid = mid[-1]
        uncertainty = (high[-1] - low[-1]) / last_price
        
        if pred_mid > last_price * 1.005:
            direction = 'long'
        elif pred_mid < last_price * 0.995:
            direction = 'short'
        else:
            direction = 'neutral'
        
        return {
            'direction': direction,
            'confidence': 0.5 + np.random.random() * 0.2,
            'low': low,
            'mid': mid,
            'high': high,
            'uncertainty': uncertainty,
            'last_price': last_price,
            'pred_price': pred_mid,
            'change_pct': (pred_mid - last_price) / last_price * 100,
            'model': 'chronos_mock'
        }
    
    def unload_model(self):
        """卸载模型"""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        self._loaded = False
        
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("Chronos 模型已卸载")
