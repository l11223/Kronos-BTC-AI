"""
Kronos BTC 终极预测系统 - Walk-Forward 验证
防止过拟合的专业验证方法
"""

import logging
from typing import Dict, List, Callable
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class WalkForwardValidator:
    """
    Walk-Forward 验证器
    
    将数据分成多个滚动窗口:
    - 训练期: 用于优化策略参数
    - 测试期: 验证策略在未见数据上的表现
    
    优势:
    - 模拟真实交易环境
    - 检测过拟合
    - 评估策略稳定性
    """
    
    def __init__(
        self,
        train_period: str = '1Y',
        test_period: str = '3M',
        step_period: str = '1M',
        n_splits: int = 8
    ):
        """
        初始化
        
        Args:
            train_period: 训练期长度
            test_period: 测试期长度
            step_period: 步进长度
            n_splits: 分割数
        """
        self.train_period = train_period
        self.test_period = test_period
        self.step_period = step_period
        self.n_splits = n_splits
    
    def validate(
        self,
        df: pd.DataFrame,
        strategy_func: Callable,
        backtest_func: Callable
    ) -> Dict:
        """
        执行 Walk-Forward 验证
        
        Args:
            df: 完整数据
            strategy_func: 策略函数 (接收训练数据，返回优化参数)
            backtest_func: 回测函数 (接收测试数据和参数，返回结果)
            
        Returns:
            验证结果
        """
        # 确保有时间索引
        if 'timestamps' in df.columns:
            df = df.set_index('timestamps')
        
        # 计算窗口大小
        train_days = self._period_to_days(self.train_period)
        test_days = self._period_to_days(self.test_period)
        step_days = self._period_to_days(self.step_period)
        
        total_days = len(df) // 24  # 假设1小时数据
        
        results = []
        sharpes = []
        returns = []
        
        # 滚动窗口
        current_pos = train_days * 24
        fold = 0
        
        while current_pos + test_days * 24 <= len(df) and fold < self.n_splits:
            # 划分数据
            train_start = current_pos - train_days * 24
            train_end = current_pos
            test_start = current_pos
            test_end = min(current_pos + test_days * 24, len(df))
            
            train_data = df.iloc[train_start:train_end].copy()
            test_data = df.iloc[test_start:test_end].copy()
            
            # 训练 (优化参数)
            try:
                params = strategy_func(train_data)
            except Exception as e:
                logger.warning(f"Fold {fold} 训练失败: {e}")
                params = {}
            
            # 测试
            try:
                result = backtest_func(test_data, params)
                result['fold'] = fold
                result['train_start'] = df.index[train_start] if hasattr(df, 'index') else train_start
                result['test_start'] = df.index[test_start] if hasattr(df, 'index') else test_start
                results.append(result)
                
                sharpes.append(result.get('sharpe_ratio', 0))
                returns.append(result.get('total_return', 0))
                
                logger.info(f"Fold {fold}: Sharpe={result.get('sharpe_ratio', 0):.2f}, Return={result.get('total_return', 0):.2f}%")
                
            except Exception as e:
                logger.warning(f"Fold {fold} 测试失败: {e}")
            
            # 移动窗口
            current_pos += step_days * 24
            fold += 1
        
        # 汇总结果
        if not sharpes:
            return {
                'status': 'failed',
                'message': '无有效结果'
            }
        
        # 计算统计
        avg_sharpe = np.mean(sharpes)
        std_sharpe = np.std(sharpes)
        avg_return = np.mean(returns)
        
        # 计算 PBO (过拟合概率)
        pbo = self._calculate_pbo(sharpes)
        
        return {
            'status': 'success',
            'n_folds': len(results),
            'avg_sharpe': avg_sharpe,
            'std_sharpe': std_sharpe,
            'sharpe_consistency': avg_sharpe / (std_sharpe + 1e-10),
            'avg_return': avg_return,
            'pbo': pbo,
            'folds': results,
            'verdict': 'PASS' if pbo < 0.5 and avg_sharpe > 0.5 else 'CAUTION' if pbo < 0.7 else 'OVERFIT'
        }
    
    def _period_to_days(self, period: str) -> int:
        """将周期字符串转换为天数"""
        if period.endswith('Y'):
            return int(period[:-1]) * 365
        elif period.endswith('M'):
            return int(period[:-1]) * 30
        elif period.endswith('W'):
            return int(period[:-1]) * 7
        elif period.endswith('D'):
            return int(period[:-1])
        else:
            return 30  # 默认30天
    
    def _calculate_pbo(self, sharpes: List[float]) -> float:
        """
        计算回测过拟合概率 (PBO)
        
        使用组合对称交叉验证 (CSCV) 的简化版本
        
        Args:
            sharpes: 各折夏普比率列表
            
        Returns:
            PBO (0-1)
        """
        if len(sharpes) < 4:
            return 0.5  # 样本不足
        
        n = len(sharpes)
        
        # 简化 PBO: 检查折叠间的一致性
        # 如果折叠间变化很大，说明可能过拟合
        
        # 计算相邻折叠的变化
        changes = []
        for i in range(1, n):
            if sharpes[i-1] != 0:
                change = abs(sharpes[i] - sharpes[i-1]) / abs(sharpes[i-1])
                changes.append(change)
        
        if not changes:
            return 0.5
        
        avg_change = np.mean(changes)
        
        # 变化越大，PBO 越高
        pbo = min(1.0, avg_change * 2)
        
        # 如果有负夏普，增加 PBO
        neg_count = sum(1 for s in sharpes if s < 0)
        pbo = min(1.0, pbo + neg_count / n * 0.3)
        
        return pbo
    
    def generate_report(self, result: Dict) -> str:
        """生成验证报告"""
        if result['status'] != 'success':
            return f"验证失败: {result.get('message', '未知错误')}"
        
        report = f"""
========================================
    Walk-Forward 验证报告
========================================
折叠数:           {result['n_folds']}
平均夏普比率:     {result['avg_sharpe']:.3f}
夏普标准差:       {result['std_sharpe']:.3f}
夏普一致性:       {result['sharpe_consistency']:.3f}
平均收益率:       {result['avg_return']:.2f}%
过拟合概率(PBO):  {result['pbo']:.3f}
----------------------------------------
结论:             {result['verdict']}
========================================

各折叠详情:
"""
        for fold in result.get('folds', []):
            report += f"  Fold {fold['fold']}: Sharpe={fold.get('sharpe_ratio', 0):.2f}, Return={fold.get('total_return', 0):.2f}%\n"
        
        return report
