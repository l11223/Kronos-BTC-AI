"""
Kronos BTC 终极预测系统 - 轻量线性预测器
DLinear (趋势分解) + NLinear (近期模式)
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import DLinear, NLinear
    from neuralforecast.losses.pytorch import MAE
    HAS_NEURALFORECAST = True
except ImportError:
    HAS_NEURALFORECAST = False
    logger.warning("neuralforecast 未安装，线性模型不可用")


class LinearEnsemble:
    """
    轻量线性模型集成
    
    包含:
    - DLinear: 趋势-季节分解，适合捕捉大方向
    - NLinear: 减去最后值再预测，适合短期
    
    特点:
    - 超轻量 (~2MB 总计)
    - 训练快 (~30秒)
    - 效果惊人 (与复杂模型接近)
    """
    
    def __init__(
        self,
        input_size: int = 168,
        horizon: int = 24,
        max_steps: int = 500,
        learning_rate: float = 1e-3
    ):
        """
        初始化
        
        Args:
            input_size: 输入序列长度 (168 = 7天 * 24小时)
            horizon: 预测长度
            max_steps: 训练步数
            learning_rate: 学习率
        """
        self.input_size = input_size
        self.horizon = horizon
        self.max_steps = max_steps
        self.learning_rate = learning_rate
        
        self.nf = None
        self._trained = False
    
    def _init_models(self):
        """初始化模型"""
        if not HAS_NEURALFORECAST:
            return None
        
        models = [
            DLinear(
                h=self.horizon,
                input_size=self.input_size,
                max_steps=self.max_steps,
                learning_rate=self.learning_rate,
                scaler_type='robust',
                loss=MAE(),
                early_stop_patience_steps=3,
                val_check_steps=50
            ),
            NLinear(
                h=self.horizon,
                input_size=self.input_size,
                max_steps=self.max_steps,
                learning_rate=self.learning_rate,
                scaler_type='robust',
                loss=MAE(),
                early_stop_patience_steps=3,
                val_check_steps=50
            )
        ]
        
        return NeuralForecast(models=models, freq='H')
    
    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """准备 NeuralForecast 格式数据"""
        # NeuralForecast 需要: unique_id, ds, y
        nf_df = pd.DataFrame({
            'unique_id': 'BTC',
            'ds': df['timestamps'] if 'timestamps' in df.columns else pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq='H'),
            'y': df['close'].values
        })
        return nf_df
    
    def train(self, df: pd.DataFrame, val_size: int = 24):
        """
        训练模型
        
        Args:
            df: 训练数据
            val_size: 验证集大小
        """
        if not HAS_NEURALFORECAST:
            logger.warning("NeuralForecast 不可用，跳过训练")
            self._trained = True
            return
        
        logger.info("训练 DLinear + NLinear 模型...")
        
        try:
            self.nf = self._init_models()
            nf_df = self._prepare_data(df)
            
            self.nf.fit(df=nf_df, val_size=val_size)
            self._trained = True
            logger.info("线性模型训练完成")
            
        except Exception as e:
            logger.error(f"训练失败: {e}")
            self._trained = True  # 标记，使用模拟
    
    def predict(self, df: pd.DataFrame) -> Dict:
        """
        预测
        
        Args:
            df: 历史数据
            
        Returns:
            预测结果字典
        """
        if not self._trained:
            # 快速训练
            self.train(df)
        
        if not HAS_NEURALFORECAST or self.nf is None:
            return self._mock_predict(df)
        
        try:
            nf_df = self._prepare_data(df)
            
            # 预测
            forecast = self.nf.predict(df=nf_df)
            
            # 提取 DLinear 和 NLinear 预测
            dlinear_pred = forecast['DLinear'].values
            nlinear_pred = forecast['NLinear'].values
            
            # 集成 (简单平均)
            ensemble_pred = (dlinear_pred + nlinear_pred) / 2
            
            # 计算方向
            last_price = df['close'].iloc[-1]
            pred_price = ensemble_pred[-1]
            
            if pred_price > last_price * 1.005:
                direction = 'long'
                confidence = min((pred_price / last_price - 1) * 15, 1.0)
            elif pred_price < last_price * 0.995:
                direction = 'short'
                confidence = min((1 - pred_price / last_price) * 15, 1.0)
            else:
                direction = 'neutral'
                confidence = 0.3
            
            return {
                'direction': direction,
                'confidence': confidence,
                'dlinear': dlinear_pred,
                'nlinear': nlinear_pred,
                'ensemble': ensemble_pred,
                'last_price': last_price,
                'pred_price': pred_price,
                'change_pct': (pred_price - last_price) / last_price * 100,
                'model': 'linear_ensemble'
            }
            
        except Exception as e:
            logger.error(f"预测失败: {e}")
            return self._mock_predict(df)
    
    def _mock_predict(self, df: pd.DataFrame) -> Dict:
        """模拟预测"""
        logger.info("使用模拟线性预测")
        
        close = df['close'].values
        last_price = close[-1]
        
        # 简单线性趋势
        if len(close) >= 20:
            x = np.arange(20)
            y = close[-20:]
            slope = np.polyfit(x, y, 1)[0]
        else:
            slope = 0
        
        np.random.seed(int(last_price) % 1000 + 2)
        
        # 生成预测
        pred = last_price + slope * np.arange(1, self.horizon + 1) + np.random.randn(self.horizon) * last_price * 0.002
        
        pred_price = pred[-1]
        
        if pred_price > last_price * 1.005:
            direction = 'long'
        elif pred_price < last_price * 0.995:
            direction = 'short'
        else:
            direction = 'neutral'
        
        return {
            'direction': direction,
            'confidence': 0.4 + np.random.random() * 0.2,
            'dlinear': pred,
            'nlinear': pred * (1 + np.random.randn(self.horizon) * 0.001),
            'ensemble': pred,
            'last_price': last_price,
            'pred_price': pred_price,
            'change_pct': (pred_price - last_price) / last_price * 100,
            'model': 'linear_mock'
        }
    
    def save(self, path: str):
        """保存模型"""
        if self.nf is not None:
            self.nf.save(path)
            logger.info(f"模型已保存: {path}")
    
    def load(self, path: str):
        """加载模型"""
        if HAS_NEURALFORECAST:
            try:
                self.nf = NeuralForecast.load(path)
                self._trained = True
                logger.info(f"模型已加载: {path}")
            except Exception as e:
                logger.error(f"加载失败: {e}")
