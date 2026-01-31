"""
Kronos BTC 终极预测系统 - 风险管理器
Kelly 仓位 + 多层止损 + 回撤控制
"""

import logging
from typing import Dict, Optional
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PositionConfig:
    """仓位配置"""
    size: float  # 仓位大小 (占总资金比例)
    entry_price: float
    stop_loss: float
    take_profit: float
    stop_type: str  # 'fixed', 'atr', 'trailing'


class RiskManager:
    """
    风险管理器
    
    功能:
    - Kelly 公式仓位计算
    - 多层止损策略
    - 回撤控制和熔断
    - 风险指标监控
    """
    
    def __init__(
        self,
        max_position: float = 0.25,
        stop_loss_pct: float = 0.05,
        atr_stop_multiplier: float = 2.0,
        trailing_stop_pct: float = 0.03,
        max_drawdown: float = 0.15,
        kelly_fraction: float = 0.5
    ):
        """
        初始化
        
        Args:
            max_position: 最大仓位比例 (25%)
            stop_loss_pct: 固定止损百分比 (5%)
            atr_stop_multiplier: ATR 止损倍数
            trailing_stop_pct: 追踪止损百分比 (3%)
            max_drawdown: 熔断回撤阈值 (15%)
            kelly_fraction: Kelly 系数 (半凯利)
        """
        self.max_position = max_position
        self.stop_loss_pct = stop_loss_pct
        self.atr_stop_multiplier = atr_stop_multiplier
        self.trailing_stop_pct = trailing_stop_pct
        self.max_drawdown = max_drawdown
        self.kelly_fraction = kelly_fraction
        
        # 交易历史
        self.trades_history = []
        self.peak_equity = 0
        self.current_equity = 0
        
        # 状态
        self.trading_enabled = True
    
    def calculate_position(
        self,
        signal_confidence: float,
        balance: float,
        win_rate: float = None,
        avg_win: float = None,
        avg_loss: float = None
    ) -> float:
        """
        计算仓位大小
        
        使用 Kelly 公式 + 置信度调整
        
        Args:
            signal_confidence: 信号置信度 (0-1)
            balance: 账户余额
            win_rate: 历史胜率 (可选)
            avg_win: 平均盈利 (可选)
            avg_loss: 平均亏损 (可选)
            
        Returns:
            仓位金额
        """
        # 默认参数
        if win_rate is None:
            win_rate = self._get_historical_win_rate()
        if avg_win is None:
            avg_win = self._get_avg_win()
        if avg_loss is None:
            avg_loss = self._get_avg_loss()
        
        # Kelly 公式: f = (p * b - q) / b
        # p = 胜率, q = 败率, b = 盈亏比
        if avg_loss == 0:
            avg_loss = 0.01
        
        b = avg_win / avg_loss
        q = 1 - win_rate
        
        kelly = win_rate - q / b
        
        # 半凯利 (更保守)
        kelly = kelly * self.kelly_fraction
        
        # 根据置信度调整
        adjusted = kelly * signal_confidence
        
        # 限制范围
        position_pct = max(0.05, min(self.max_position, adjusted))
        
        return balance * position_pct
    
    def get_stop_loss_price(
        self,
        entry_price: float,
        direction: str,
        atr: float = None
    ) -> Dict[str, float]:
        """
        计算多层止损价格
        
        Args:
            entry_price: 入场价格
            direction: 方向 ('long' 或 'short')
            atr: ATR 值 (可选)
            
        Returns:
            多层止损价格字典
        """
        stops = {}
        
        if direction == 'long':
            # 固定止损
            stops['fixed'] = entry_price * (1 - self.stop_loss_pct)
            
            # ATR 止损
            if atr:
                stops['atr'] = entry_price - self.atr_stop_multiplier * atr
            
            # 追踪止损初始值
            stops['trailing'] = entry_price * (1 - self.trailing_stop_pct)
            
        else:  # short
            stops['fixed'] = entry_price * (1 + self.stop_loss_pct)
            
            if atr:
                stops['atr'] = entry_price + self.atr_stop_multiplier * atr
            
            stops['trailing'] = entry_price * (1 + self.trailing_stop_pct)
        
        # 使用最紧的止损
        if direction == 'long':
            stops['recommended'] = max(v for v in stops.values() if v is not None)
        else:
            stops['recommended'] = min(v for v in stops.values() if v is not None)
        
        return stops
    
    def update_trailing_stop(
        self,
        current_price: float,
        current_stop: float,
        direction: str
    ) -> float:
        """
        更新追踪止损
        
        Args:
            current_price: 当前价格
            current_stop: 当前止损
            direction: 方向
            
        Returns:
            新止损价格
        """
        if direction == 'long':
            new_stop = current_price * (1 - self.trailing_stop_pct)
            return max(current_stop, new_stop)
        else:
            new_stop = current_price * (1 + self.trailing_stop_pct)
            return min(current_stop, new_stop)
    
    def check_drawdown(self, current_equity: float) -> Dict:
        """
        检查回撤，判断是否需要熔断
        
        Args:
            current_equity: 当前权益
            
        Returns:
            状态字典
        """
        self.current_equity = current_equity
        
        # 更新峰值
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity
        
        # 计算回撤
        if self.peak_equity > 0:
            drawdown = (self.peak_equity - current_equity) / self.peak_equity
        else:
            drawdown = 0
        
        # 检查熔断
        if drawdown >= self.max_drawdown:
            self.trading_enabled = False
            return {
                'action': 'STOP_TRADING',
                'reason': f'回撤触及熔断线 {self.max_drawdown:.1%}',
                'drawdown': drawdown,
                'peak': self.peak_equity,
                'current': current_equity
            }
        elif drawdown >= self.max_drawdown * 0.8:
            return {
                'action': 'WARNING',
                'reason': f'回撤接近熔断线 (当前: {drawdown:.1%})',
                'drawdown': drawdown,
                'peak': self.peak_equity,
                'current': current_equity
            }
        else:
            return {
                'action': 'CONTINUE',
                'drawdown': drawdown,
                'peak': self.peak_equity,
                'current': current_equity
            }
    
    def record_trade(
        self,
        entry_price: float,
        exit_price: float,
        direction: str,
        size: float
    ):
        """记录交易"""
        if direction == 'long':
            pnl = (exit_price / entry_price - 1) * size
        else:
            pnl = (entry_price / exit_price - 1) * size
        
        self.trades_history.append({
            'entry': entry_price,
            'exit': exit_price,
            'direction': direction,
            'size': size,
            'pnl': pnl,
            'pnl_pct': pnl / size * 100,
            'timestamp': datetime.now()
        })
    
    def _get_historical_win_rate(self) -> float:
        """获取历史胜率"""
        if not self.trades_history:
            return 0.55  # 默认
        
        wins = sum(1 for t in self.trades_history if t['pnl'] > 0)
        return wins / len(self.trades_history)
    
    def _get_avg_win(self) -> float:
        """获取平均盈利"""
        wins = [t['pnl_pct'] for t in self.trades_history if t['pnl'] > 0]
        if not wins:
            return 0.02  # 默认 2%
        return np.mean(wins) / 100
    
    def _get_avg_loss(self) -> float:
        """获取平均亏损"""
        losses = [abs(t['pnl_pct']) for t in self.trades_history if t['pnl'] < 0]
        if not losses:
            return 0.01  # 默认 1%
        return np.mean(losses) / 100
    
    def get_risk_metrics(self) -> Dict:
        """获取风险指标"""
        if not self.trades_history:
            return {
                'win_rate': 0.55,
                'avg_win': 0.02,
                'avg_loss': 0.01,
                'profit_factor': 2.0,
                'sharpe': 0,
                'max_drawdown': 0
            }
        
        pnls = [t['pnl_pct'] for t in self.trades_history]
        wins = [p for p in pnls if p > 0]
        losses = [abs(p) for p in pnls if p < 0]
        
        win_rate = len(wins) / len(pnls) if pnls else 0
        avg_win = np.mean(wins) if wins else 0
        avg_loss = np.mean(losses) if losses else 0.01
        
        gross_profit = sum(wins) if wins else 0
        gross_loss = sum(losses) if losses else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        
        # 夏普
        if len(pnls) > 1 and np.std(pnls) > 0:
            sharpe = np.mean(pnls) / np.std(pnls) * np.sqrt(252)
        else:
            sharpe = 0
        
        return {
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'sharpe': sharpe,
            'total_trades': len(pnls),
            'current_drawdown': (self.peak_equity - self.current_equity) / self.peak_equity if self.peak_equity > 0 else 0
        }
    
    def reset_circuit_breaker(self):
        """重置熔断"""
        self.trading_enabled = True
        self.peak_equity = self.current_equity
        logger.info("熔断已重置")
    
    def can_trade(self) -> bool:
        """检查是否可以交易"""
        return self.trading_enabled
