"""
Kronos BTC 终极预测系统 - Monte Carlo 模拟
稳健性测试和风险评估
"""

import logging
from typing import Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MonteCarloSimulator:
    """
    Monte Carlo 模拟器
    
    通过随机重采样历史收益，生成大量可能的资金曲线
    用于评估策略的稳健性和最坏情况
    """
    
    def __init__(self, n_simulations: int = 1000, confidence_level: float = 0.95):
        """
        初始化
        
        Args:
            n_simulations: 模拟次数
            confidence_level: 置信水平
        """
        self.n_simulations = n_simulations
        self.confidence_level = confidence_level
    
    def simulate(
        self,
        returns: np.ndarray,
        initial_capital: float = 10000,
        n_periods: int = None
    ) -> Dict:
        """
        运行 Monte Carlo 模拟
        
        Args:
            returns: 历史收益率序列
            initial_capital: 初始资金
            n_periods: 模拟周期数 (默认使用历史长度)
            
        Returns:
            模拟结果
        """
        if n_periods is None:
            n_periods = len(returns)
        
        returns = np.array(returns)
        returns = returns[~np.isnan(returns)]  # 移除 NaN
        
        if len(returns) < 10:
            logger.warning("收益率数据不足")
            return self._default_result()
        
        # 运行模拟
        final_values = []
        max_drawdowns = []
        sharpe_ratios = []
        
        for _ in range(self.n_simulations):
            # 随机重采样
            sampled_returns = np.random.choice(returns, size=n_periods, replace=True)
            
            # 计算资金曲线
            equity = initial_capital * np.cumprod(1 + sampled_returns)
            
            # 最终价值
            final_values.append(equity[-1])
            
            # 最大回撤
            peak = np.maximum.accumulate(equity)
            drawdown = (peak - equity) / peak
            max_drawdowns.append(np.max(drawdown))
            
            # 夏普比率
            if np.std(sampled_returns) > 0:
                sharpe = np.mean(sampled_returns) / np.std(sampled_returns) * np.sqrt(252 * 24)
            else:
                sharpe = 0
            sharpe_ratios.append(sharpe)
        
        # 计算统计量
        final_values = np.array(final_values)
        max_drawdowns = np.array(max_drawdowns)
        sharpe_ratios = np.array(sharpe_ratios)
        
        # 置信区间
        lower_pct = (1 - self.confidence_level) / 2
        upper_pct = 1 - lower_pct
        
        return {
            'n_simulations': self.n_simulations,
            'confidence_level': self.confidence_level,
            
            # 最终价值分布
            'final_value': {
                'mean': np.mean(final_values),
                'median': np.median(final_values),
                'std': np.std(final_values),
                'lower': np.percentile(final_values, lower_pct * 100),
                'upper': np.percentile(final_values, upper_pct * 100),
                'worst_5pct': np.percentile(final_values, 5)
            },
            
            # 最大回撤分布
            'max_drawdown': {
                'mean': np.mean(max_drawdowns) * 100,
                'median': np.median(max_drawdowns) * 100,
                'worst_5pct': np.percentile(max_drawdowns, 95) * 100,
                'worst_1pct': np.percentile(max_drawdowns, 99) * 100
            },
            
            # 夏普比率分布
            'sharpe_ratio': {
                'mean': np.mean(sharpe_ratios),
                'median': np.median(sharpe_ratios),
                'std': np.std(sharpe_ratios),
                'lower': np.percentile(sharpe_ratios, lower_pct * 100),
                'upper': np.percentile(sharpe_ratios, upper_pct * 100)
            },
            
            # 风险评估
            'risk_metrics': {
                'probability_of_loss': np.mean(final_values < initial_capital),
                'probability_of_50pct_loss': np.mean(final_values < initial_capital * 0.5),
                'expected_shortfall_5pct': np.mean(final_values[final_values < np.percentile(final_values, 5)])
            },
            
            # 原始数据 (用于绘图)
            'raw': {
                'final_values': final_values,
                'max_drawdowns': max_drawdowns,
                'sharpe_ratios': sharpe_ratios
            }
        }
    
    def _default_result(self) -> Dict:
        """返回默认结果"""
        return {
            'n_simulations': 0,
            'confidence_level': self.confidence_level,
            'final_value': {'mean': 0, 'median': 0, 'std': 0},
            'max_drawdown': {'mean': 0, 'median': 0, 'worst_5pct': 0},
            'sharpe_ratio': {'mean': 0, 'median': 0, 'std': 0},
            'risk_metrics': {},
            'raw': {}
        }
    
    def bootstrap_confidence_interval(
        self,
        returns: np.ndarray,
        metric_func,
        n_bootstrap: int = 1000
    ) -> Dict:
        """
        Bootstrap 置信区间估计
        
        Args:
            returns: 收益率
            metric_func: 计算指标的函数
            n_bootstrap: Bootstrap 次数
            
        Returns:
            置信区间
        """
        metrics = []
        
        for _ in range(n_bootstrap):
            sampled = np.random.choice(returns, size=len(returns), replace=True)
            metric = metric_func(sampled)
            metrics.append(metric)
        
        metrics = np.array(metrics)
        
        return {
            'mean': np.mean(metrics),
            'std': np.std(metrics),
            'lower_95': np.percentile(metrics, 2.5),
            'upper_95': np.percentile(metrics, 97.5)
        }
    
    def generate_report(self, result: Dict) -> str:
        """生成报告"""
        fv = result.get('final_value', {})
        md = result.get('max_drawdown', {})
        sr = result.get('sharpe_ratio', {})
        rm = result.get('risk_metrics', {})
        
        report = f"""
========================================
    Monte Carlo 模拟报告
========================================
模拟次数:         {result.get('n_simulations', 0)}
置信水平:         {result.get('confidence_level', 0.95):.0%}

最终资金分布:
  均值:           ${fv.get('mean', 0):,.2f}
  中位数:         ${fv.get('median', 0):,.2f}
  95%置信区间:    ${fv.get('lower', 0):,.2f} ~ ${fv.get('upper', 0):,.2f}
  最差5%:         ${fv.get('worst_5pct', 0):,.2f}

最大回撤分布:
  均值:           {md.get('mean', 0):.2f}%
  最差5%:         {md.get('worst_5pct', 0):.2f}%
  最差1%:         {md.get('worst_1pct', 0):.2f}%

夏普比率分布:
  均值:           {sr.get('mean', 0):.3f}
  标准差:         {sr.get('std', 0):.3f}

风险评估:
  亏损概率:       {rm.get('probability_of_loss', 0):.1%}
  腰斩概率:       {rm.get('probability_of_50pct_loss', 0):.1%}
========================================
"""
        return report
