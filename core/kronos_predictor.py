"""
Kronos BTC 终极预测系统 - Kronos 预测器封装
K线形态专家，预测完整 OHLCV
"""

import sys
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 添加模型路径
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import torch
    from model import Kronos, KronosTokenizer, KronosPredictor as BasePredictor
    HAS_KRONOS = True
except ImportError as e:
    HAS_KRONOS = False
    logger.warning(f"Kronos 模型加载失败: {e}")


class KronosPredictor:
    """
    Kronos K线预测器
    
    特点:
    - 专门为 K 线预测设计
    - 输出完整 OHLCV 预测
    - 基于 BSQ 量化的 Decoder-only Transformer
    """
    
    MODEL_ID = "shiyu-coder/Kronos-small"
    TOKENIZER_ID = "shiyu-coder/Kronos-tokenizer"
    
    def __init__(
        self,
        model_path: str = None,
        tokenizer_path: str = None,
        device: str = "auto",
        max_context: int = 512,
        clip: float = 5.0
    ):
        """
        初始化 Kronos 预测器
        
        Args:
            model_path: 模型路径 (默认使用 HuggingFace)
            tokenizer_path: Tokenizer 路径
            device: 设备 ('auto', 'cuda', 'cpu', 'mps')
            max_context: 最大上下文长度
            clip: 归一化裁剪范围
        """
        self.model_path = model_path or self.MODEL_ID
        self.tokenizer_path = tokenizer_path or self.TOKENIZER_ID
        self.max_context = max_context
        self.clip = clip
        self.device = self._get_device(device)
        
        self.model = None
        self.tokenizer = None
        self.predictor = None
        self._loaded = False
    
    def _get_device(self, device: str) -> str:
        """获取设备"""
        if device != "auto":
            return device
        
        if HAS_KRONOS:
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
        return "cpu"
    
    def load_model(self):
        """加载模型"""
        if self._loaded:
            return
        
        if not HAS_KRONOS:
            logger.warning("Kronos 模型不可用，将使用模拟预测")
            self._loaded = True
            return
        
        logger.info(f"加载 Kronos 模型: {self.model_path}")
        
        try:
            self.tokenizer = KronosTokenizer.from_pretrained(self.tokenizer_path)
            self.model = Kronos.from_pretrained(self.model_path)
            
            self.predictor = BasePredictor(
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device,
                max_context=self.max_context,
                clip=self.clip
            )
            
            self._loaded = True
            logger.info(f"Kronos 模型加载成功，设备: {self.device}")
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            self._loaded = True  # 标记为已加载，使用模拟
    
    def predict(
        self,
        df: pd.DataFrame,
        pred_len: int = 24,
        temperature: float = 1.0,
        top_p: float = 0.9,
        sample_count: int = 5
    ) -> Dict:
        """
        预测未来 K 线
        
        Args:
            df: 历史数据 DataFrame (需要 open, high, low, close, volume)
            pred_len: 预测长度
            temperature: 采样温度
            top_p: nucleus 采样阈值
            sample_count: 采样次数 (内部平均)
            
        Returns:
            预测结果字典
        """
        self.load_model()
        
        # 检查是否有真实模型
        if self.predictor is None:
            return self._mock_predict(df, pred_len)
        
        try:
            # 准备时间戳
            last_time = df['timestamps'].iloc[-1] if 'timestamps' in df.columns else pd.Timestamp.now()
            
            # 推断时间频率
            if len(df) > 1 and 'timestamps' in df.columns:
                freq = df['timestamps'].diff().median()
            else:
                freq = pd.Timedelta(hours=1)
            
            x_timestamp = df['timestamps'] if 'timestamps' in df.columns else pd.date_range(end=last_time, periods=len(df), freq=freq)
            y_timestamp = pd.date_range(start=last_time + freq, periods=pred_len, freq=freq)
            
            # 调用预测
            pred_df = self.predictor.predict(
                df=df,
                x_timestamp=x_timestamp,
                y_timestamp=y_timestamp,
                pred_len=pred_len,
                T=temperature,
                top_p=top_p,
                sample_count=sample_count,
                verbose=False
            )
            
            # 计算预测方向
            last_close = df['close'].iloc[-1]
            pred_close = pred_df['close'].iloc[-1]
            
            if pred_close > last_close * 1.01:
                direction = 'long'
                confidence = min((pred_close / last_close - 1) * 10, 1.0)
            elif pred_close < last_close * 0.99:
                direction = 'short'
                confidence = min((1 - pred_close / last_close) * 10, 1.0)
            else:
                direction = 'neutral'
                confidence = 0.3
            
            return {
                'direction': direction,
                'confidence': confidence,
                'predictions': pred_df,
                'last_close': last_close,
                'pred_close': pred_close,
                'change_pct': (pred_close - last_close) / last_close * 100,
                'model': 'kronos'
            }
            
        except Exception as e:
            logger.error(f"Kronos 预测失败: {e}")
            return self._mock_predict(df, pred_len)
    
    def _mock_predict(self, df: pd.DataFrame, pred_len: int) -> Dict:
        """模拟预测 (当真实模型不可用时)"""
        logger.info("使用模拟 Kronos 预测")
        
        last_close = df['close'].iloc[-1]
        
        # 简单趋势延续 + 噪声
        trend = df['close'].pct_change().rolling(20).mean().iloc[-1]
        if pd.isna(trend):
            trend = 0
        
        np.random.seed(int(last_close) % 1000)
        
        # 生成预测
        pred_returns = trend + np.random.randn(pred_len) * 0.01
        pred_prices = last_close * np.cumprod(1 + pred_returns)
        
        # 生成 OHLCV
        timestamps = pd.date_range(start=pd.Timestamp.now(), periods=pred_len, freq='H')
        pred_df = pd.DataFrame({
            'timestamps': timestamps,
            'open': pred_prices * (1 + np.random.randn(pred_len) * 0.002),
            'high': pred_prices * (1 + np.abs(np.random.randn(pred_len) * 0.005)),
            'low': pred_prices * (1 - np.abs(np.random.randn(pred_len) * 0.005)),
            'close': pred_prices,
            'volume': np.abs(np.random.randn(pred_len) * 1000 + 5000)
        })
        
        pred_close = pred_prices[-1]
        
        if pred_close > last_close * 1.01:
            direction = 'long'
        elif pred_close < last_close * 0.99:
            direction = 'short'
        else:
            direction = 'neutral'
        
        return {
            'direction': direction,
            'confidence': 0.5 + np.random.random() * 0.3,
            'predictions': pred_df,
            'last_close': last_close,
            'pred_close': pred_close,
            'change_pct': (pred_close - last_close) / last_close * 100,
            'model': 'kronos_mock'
        }
    
    def unload_model(self):
        """卸载模型释放内存"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        if self.predictor is not None:
            del self.predictor
            self.predictor = None
        self._loaded = False
        
        if HAS_KRONOS and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("Kronos 模型已卸载")
