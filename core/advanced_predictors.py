"""
Kronos BTC 终极预测系统 - 先进预测模型集成
TimesFM, PatchTST, TimeMixer 等最新模型
"""

import logging
from typing import Dict, Optional, List, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ============================================
# 模型注册表
# ============================================

@dataclass
class ModelInfo:
    """模型信息"""
    name: str
    version: str
    memory_mb: int
    speed: str  # 'fast', 'medium', 'slow'
    accuracy: str  # 'good', 'better', 'best'
    requires_training: bool = False


MODEL_REGISTRY = {
    'timesfm': ModelInfo('TimesFM', '1.0', 400, 'fast', 'best', False),
    'chronos': ModelInfo('Chronos-Bolt', '1.0', 200, 'fast', 'better', False),
    'patchtst': ModelInfo('PatchTST', '1.0', 50, 'medium', 'better', True),
    'dlinear': ModelInfo('DLinear', '1.0', 5, 'fast', 'good', True),
    'nlinear': ModelInfo('NLinear', '1.0', 5, 'fast', 'good', True),
    'kronos': ModelInfo('Kronos', '1.0', 100, 'medium', 'best', False),
}


# ============================================
# 基础预测器接口
# ============================================

class BasePredictor(ABC):
    """预测器基类"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self._loaded = False
        self.model = None
    
    @abstractmethod
    def load_model(self):
        """加载模型"""
        pass
    
    @abstractmethod
    def predict(self, data: pd.DataFrame, horizon: int) -> Dict:
        """预测"""
        pass
    
    def unload_model(self):
        """卸载模型"""
        self.model = None
        self._loaded = False


# ============================================
# TimesFM 预测器 (Google最新)
# ============================================

class TimesFMPredictor(BasePredictor):
    """
    TimesFM 预测器
    
    Google Research 最新时序预测模型
    - 零样本预测能力
    - 支持任意预测长度
    - 高效推理
    """
    
    def __init__(self, config: Dict = None):
        super().__init__(config)
        self.context_length = config.get('context_length', 512) if config else 512
        self.backend = config.get('backend', 'cpu') if config else 'cpu'
    
    def load_model(self):
        """加载 TimesFM 模型"""
        if self._loaded:
            return
        
        try:
            import timesfm
            
            self.model = timesfm.TimesFm(
                context_len=self.context_length,
                horizon_len=128,
                input_patch_len=32,
                output_patch_len=128,
                num_layers=20,
                model_dims=1280,
                backend=self.backend
            )
            
            self.model.load_from_checkpoint(repo_id="google/timesfm-1.0-200m")
            
            self._loaded = True
            logger.info("TimesFM 模型加载成功")
            
        except ImportError:
            logger.warning("timesfm 未安装，使用模拟预测")
            self._loaded = True
        except Exception as e:
            logger.error(f"TimesFM 加载失败: {e}")
            self._loaded = True
    
    def predict(self, data: pd.DataFrame, horizon: int = 24) -> Dict:
        """预测"""
        self.load_model()
        
        prices = data['close'].values
        
        if self.model is not None:
            try:
                # TimesFM 预测
                forecast, _ = self.model.forecast(
                    [prices[-self.context_length:]],
                    freq=[0]  # 未知频率
                )
                
                pred = forecast[0][:horizon]
                
                # 计算方向
                last_price = prices[-1]
                pred_price = pred[-1]
                
                return self._format_result(pred, last_price, pred_price, 'timesfm')
                
            except Exception as e:
                logger.error(f"TimesFM 预测失败: {e}")
        
        return self._mock_predict(prices, horizon)
    
    def _format_result(self, pred, last_price, pred_price, model_name) -> Dict:
        """格式化预测结果"""
        if pred_price > last_price * 1.005:
            direction = 'long'
            confidence = min((pred_price / last_price - 1) * 15, 0.95)
        elif pred_price < last_price * 0.995:
            direction = 'short'
            confidence = min((1 - pred_price / last_price) * 15, 0.95)
        else:
            direction = 'neutral'
            confidence = 0.3
        
        return {
            'direction': direction,
            'confidence': confidence,
            'predictions': pred,
            'last_price': last_price,
            'pred_price': pred_price,
            'change_pct': (pred_price - last_price) / last_price * 100,
            'model': model_name
        }
    
    def _mock_predict(self, prices, horizon) -> Dict:
        """模拟预测"""
        last_price = prices[-1]
        
        # 使用简单趋势
        if len(prices) >= 20:
            trend = (prices[-1] / prices[-20] - 1) / 20
        else:
            trend = 0
        
        np.random.seed(int(last_price) % 1000)
        pred = last_price * np.cumprod(1 + trend + np.random.randn(horizon) * 0.005)
        
        return self._format_result(pred, last_price, pred[-1], 'timesfm_mock')


# ============================================
# PatchTST 预测器
# ============================================

class PatchTSTPredictor(BasePredictor):
    """
    PatchTST 预测器
    
    基于 Transformer 的 Patch 时序预测
    - 将时序分割成 patches
    - 自注意力机制捕捉长距离依赖
    """
    
    def __init__(self, config: Dict = None):
        super().__init__(config)
        self.input_size = config.get('input_size', 168) if config else 168
        self.horizon = config.get('horizon', 24) if config else 24
        self.patch_len = config.get('patch_len', 16) if config else 16
        self.nf = None
        self._trained = False
    
    def load_model(self):
        """加载/初始化 PatchTST"""
        if self._loaded:
            return
        
        try:
            from neuralforecast import NeuralForecast
            from neuralforecast.models import PatchTST
            from neuralforecast.losses.pytorch import MAE
            
            model = PatchTST(
                h=self.horizon,
                input_size=self.input_size,
                patch_len=self.patch_len,
                stride=self.patch_len // 2,
                hidden_size=128,
                n_heads=4,
                max_steps=200,
                learning_rate=1e-3,
                scaler_type='robust',
                loss=MAE(),
                early_stop_patience_steps=3
            )
            
            self.nf = NeuralForecast(models=[model], freq='h')
            self._loaded = True
            logger.info("PatchTST 初始化成功")
            
        except ImportError:
            logger.warning("neuralforecast 未安装")
            self._loaded = True
        except Exception as e:
            logger.error(f"PatchTST 初始化失败: {e}")
            self._loaded = True
    
    def train(self, df: pd.DataFrame):
        """训练模型"""
        if self.nf is None:
            return
        
        nf_df = pd.DataFrame({
            'unique_id': 'BTC',
            'ds': df['timestamps'] if 'timestamps' in df.columns else pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq='h'),
            'y': df['close'].values
        })
        
        self.nf.fit(df=nf_df, val_size=24)
        self._trained = True
        logger.info("PatchTST 训练完成")
    
    def predict(self, data: pd.DataFrame, horizon: int = None) -> Dict:
        """预测"""
        self.load_model()
        
        if not self._trained and self.nf is not None:
            self.train(data)
        
        if self.nf is None:
            return self._mock_predict(data['close'].values, horizon or self.horizon)
        
        try:
            nf_df = pd.DataFrame({
                'unique_id': 'BTC',
                'ds': data['timestamps'] if 'timestamps' in data.columns else pd.date_range(end=pd.Timestamp.now(), periods=len(data), freq='h'),
                'y': data['close'].values
            })
            
            forecast = self.nf.predict(df=nf_df)
            pred = forecast['PatchTST'].values
            
            last_price = data['close'].iloc[-1]
            pred_price = pred[-1]
            
            return self._format_result(pred, last_price, pred_price, 'patchtst')
            
        except Exception as e:
            logger.error(f"PatchTST 预测失败: {e}")
            return self._mock_predict(data['close'].values, horizon or self.horizon)
    
    def _format_result(self, pred, last_price, pred_price, model_name) -> Dict:
        """格式化结果"""
        if pred_price > last_price * 1.005:
            direction = 'long'
            confidence = min((pred_price / last_price - 1) * 12, 0.9)
        elif pred_price < last_price * 0.995:
            direction = 'short'
            confidence = min((1 - pred_price / last_price) * 12, 0.9)
        else:
            direction = 'neutral'
            confidence = 0.3
        
        return {
            'direction': direction,
            'confidence': confidence,
            'predictions': pred,
            'last_price': last_price,
            'pred_price': pred_price,
            'change_pct': (pred_price - last_price) / last_price * 100,
            'model': model_name
        }
    
    def _mock_predict(self, prices, horizon) -> Dict:
        """模拟预测"""
        last_price = prices[-1]
        
        np.random.seed(int(last_price) % 1000 + 100)
        trend = np.polyfit(range(min(20, len(prices))), prices[-min(20, len(prices)):], 1)[0]
        pred = last_price + trend * np.arange(1, horizon + 1) + np.random.randn(horizon) * last_price * 0.002
        
        return self._format_result(pred, last_price, pred[-1], 'patchtst_mock')


# ============================================
# 模型集成管理器
# ============================================

class ModelEnsembleManager:
    """
    模型集成管理器
    
    功能:
    - 动态加载/卸载模型
    - 内存管理
    - 模型性能追踪
    """
    
    def __init__(self, max_memory_mb: int = 1000):
        self.max_memory_mb = max_memory_mb
        self.loaded_models: Dict[str, BasePredictor] = {}
        self.performance_history: Dict[str, List[float]] = {}
    
    def load_model(self, model_name: str, config: Dict = None) -> Optional[BasePredictor]:
        """加载模型"""
        if model_name in self.loaded_models:
            return self.loaded_models[model_name]
        
        # 检查内存
        current_memory = sum(
            MODEL_REGISTRY[name].memory_mb
            for name in self.loaded_models
            if name in MODEL_REGISTRY
        )
        
        if model_name in MODEL_REGISTRY:
            needed = MODEL_REGISTRY[model_name].memory_mb
            if current_memory + needed > self.max_memory_mb:
                self._free_memory(needed)
        
        # 创建模型
        predictor = self._create_predictor(model_name, config)
        if predictor:
            self.loaded_models[model_name] = predictor
        
        return predictor
    
    def _create_predictor(self, model_name: str, config: Dict = None) -> Optional[BasePredictor]:
        """创建预测器实例"""
        predictor_map = {
            'timesfm': TimesFMPredictor,
            'patchtst': PatchTSTPredictor,
        }
        
        cls = predictor_map.get(model_name)
        if cls:
            return cls(config)
        
        return None
    
    def _free_memory(self, needed_mb: int):
        """释放内存"""
        # 按性能排序，卸载表现最差的模型
        sorted_models = sorted(
            self.loaded_models.keys(),
            key=lambda x: np.mean(self.performance_history.get(x, [0.5]))
        )
        
        current_memory = sum(
            MODEL_REGISTRY[name].memory_mb
            for name in self.loaded_models
            if name in MODEL_REGISTRY
        )
        
        for model_name in sorted_models:
            if current_memory <= self.max_memory_mb - needed_mb:
                break
            
            if model_name in self.loaded_models:
                self.loaded_models[model_name].unload_model()
                del self.loaded_models[model_name]
                if model_name in MODEL_REGISTRY:
                    current_memory -= MODEL_REGISTRY[model_name].memory_mb
                logger.info(f"卸载模型: {model_name}")
    
    def record_performance(self, model_name: str, accuracy: float):
        """记录模型表现"""
        if model_name not in self.performance_history:
            self.performance_history[model_name] = []
        
        self.performance_history[model_name].append(accuracy)
        
        # 只保留最近100条记录
        if len(self.performance_history[model_name]) > 100:
            self.performance_history[model_name] = self.performance_history[model_name][-100:]
    
    def get_best_models(self, n: int = 3) -> List[str]:
        """获取表现最好的模型"""
        if not self.performance_history:
            return list(MODEL_REGISTRY.keys())[:n]
        
        sorted_models = sorted(
            self.performance_history.keys(),
            key=lambda x: np.mean(self.performance_history[x]),
            reverse=True
        )
        
        return sorted_models[:n]
    
    def predict_ensemble(self, data: pd.DataFrame, models: List[str] = None, horizon: int = 24) -> Dict:
        """集成预测"""
        if models is None:
            models = self.get_best_models(3)
        
        predictions = {}
        directions = []
        confidences = []
        
        for model_name in models:
            predictor = self.load_model(model_name)
            if predictor:
                try:
                    result = predictor.predict(data, horizon)
                    predictions[model_name] = result
                    directions.append(result['direction'])
                    confidences.append(result['confidence'])
                except Exception as e:
                    logger.error(f"{model_name} 预测失败: {e}")
        
        # 投票
        if not directions:
            return {
                'direction': 'neutral',
                'confidence': 0.3,
                'predictions': predictions,
                'model': 'ensemble'
            }
        
        long_count = sum(1 for d in directions if d == 'long')
        short_count = sum(1 for d in directions if d == 'short')
        
        if long_count > short_count:
            direction = 'long'
            agreement = long_count / len(directions)
        elif short_count > long_count:
            direction = 'short'
            agreement = short_count / len(directions)
        else:
            direction = 'neutral'
            agreement = 0.5
        
        avg_confidence = np.mean(confidences) if confidences else 0.5
        
        return {
            'direction': direction,
            'confidence': avg_confidence * agreement,
            'predictions': predictions,
            'agreement': agreement,
            'model': 'ensemble'
        }
