"""
Kronos BTC 终极预测系统 - 高级风控系统 v2.0
参考 Hummingbot 模块化设计
"""

import logging
from typing import Dict, List, Optional, Callable, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from decimal import Decimal
import json
import threading
from collections import deque

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ============================================
# 风险事件类型
# ============================================

class RiskEventType(Enum):
    """风险事件类型"""
    POSITION_LIMIT = "position_limit"
    DRAWDOWN_ALERT = "drawdown_alert"
    DRAWDOWN_BREACH = "drawdown_breach"
    LOSS_LIMIT = "loss_limit"
    VOLATILITY_SPIKE = "volatility_spike"
    CONNECTION_LOST = "connection_lost"
    API_ERROR = "api_error"


@dataclass
class RiskEvent:
    """风险事件"""
    event_type: RiskEventType
    severity: str  # 'info', 'warning', 'critical'
    message: str
    timestamp: datetime = field(default_factory=datetime.now)
    data: Dict = field(default_factory=dict)


@dataclass
class RiskLimits:
    """风险限制配置"""
    # 仓位限制
    max_position_size: float = 0.25  # 最大仓位占比
    max_single_trade: float = 0.10   # 单笔最大交易占比
    max_open_trades: int = 5         # 最大同时持仓数
    
    # 损失限制
    max_daily_loss: float = 0.05     # 每日最大损失
    max_weekly_loss: float = 0.10    # 每周最大损失
    max_drawdown: float = 0.15       # 最大回撤
    
    # 波动性限制
    max_volatility: float = 0.05     # 最大允许波动率
    volatility_cooldown: int = 3600  # 波动性冷却期(秒)
    
    # Kelly 参数
    kelly_fraction: float = 0.5      # Kelly 系数 (半凯利)
    min_win_rate: float = 0.4        # 最低胜率要求


# ============================================
# 仓位管理器
# ============================================

class PositionManager:
    """
    仓位管理器
    
    功能:
    - Kelly 公式计算最优仓位
    - 动态仓位调整
    - 相关性检查
    """
    
    def __init__(self, limits: RiskLimits):
        self.limits = limits
        self.positions: Dict[str, float] = {}
        self.trade_history: List[Dict] = []
    
    def calculate_kelly_position(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        confidence: float = 1.0
    ) -> float:
        """
        Kelly 公式计算仓位
        
        f* = (p * b - q) / b
        其中: p=胜率, q=1-p, b=盈亏比
        
        Args:
            win_rate: 历史胜率
            avg_win: 平均盈利
            avg_loss: 平均亏损
            confidence: 信号置信度
            
        Returns:
            最优仓位比例
        """
        if win_rate < self.limits.min_win_rate:
            logger.warning(f"胜率 {win_rate:.1%} 低于最低要求 {self.limits.min_win_rate:.1%}")
            return self.limits.max_single_trade * 0.5
        
        if avg_loss <= 0:
            avg_loss = 0.01
        
        b = avg_win / avg_loss  # 盈亏比
        q = 1 - win_rate
        
        # Kelly 公式
        kelly = win_rate - q / b
        
        # 应用 Kelly 系数 (更保守)
        kelly *= self.limits.kelly_fraction
        
        # 根据置信度调整
        kelly *= confidence
        
        # 限制范围
        kelly = max(0.01, min(self.limits.max_single_trade, kelly))
        
        return kelly
    
    def calculate_position_size(
        self,
        account_balance: float,
        signal_confidence: float,
        entry_price: float,
        stop_loss_price: float
    ) -> float:
        """
        计算具体仓位大小
        
        基于风险金额 = 账户 * 风险比例 / 止损距离
        """
        # 获取历史统计
        stats = self._get_trade_stats()
        
        # 计算 Kelly 仓位比例
        kelly_pct = self.calculate_kelly_position(
            win_rate=stats['win_rate'],
            avg_win=stats['avg_win'],
            avg_loss=stats['avg_loss'],
            confidence=signal_confidence
        )
        
        # 计算止损距离
        stop_distance = abs(entry_price - stop_loss_price) / entry_price
        
        # 基于风险的仓位
        risk_amount = account_balance * kelly_pct
        position_size = risk_amount / stop_distance
        
        # 限制最大仓位
        max_position = account_balance * self.limits.max_position_size
        position_size = min(position_size, max_position)
        
        return position_size
    
    def _get_trade_stats(self) -> Dict:
        """获取交易统计"""
        if len(self.trade_history) < 10:
            return {
                'win_rate': 0.55,
                'avg_win': 0.02,
                'avg_loss': 0.01
            }
        
        wins = [t['pnl'] for t in self.trade_history if t['pnl'] > 0]
        losses = [abs(t['pnl']) for t in self.trade_history if t['pnl'] <= 0]
        
        return {
            'win_rate': len(wins) / len(self.trade_history),
            'avg_win': np.mean(wins) if wins else 0.02,
            'avg_loss': np.mean(losses) if losses else 0.01
        }
    
    def record_trade(self, pnl: float, pnl_pct: float):
        """记录交易"""
        self.trade_history.append({
            'timestamp': datetime.now(),
            'pnl': pnl,
            'pnl_pct': pnl_pct
        })
        
        # 保留最近100条
        if len(self.trade_history) > 100:
            self.trade_history = self.trade_history[-100:]


# ============================================
# 止损管理器
# ============================================

class StopLossManager:
    """
    止损管理器
    
    功能:
    - 固定止损
    - ATR 动态止损
    - 追踪止损
    - 时间止损
    """
    
    def __init__(
        self,
        fixed_stop_pct: float = 0.05,
        atr_multiplier: float = 2.0,
        trailing_stop_pct: float = 0.03,
        time_stop_hours: int = 48
    ):
        self.fixed_stop_pct = fixed_stop_pct
        self.atr_multiplier = atr_multiplier
        self.trailing_stop_pct = trailing_stop_pct
        self.time_stop_hours = time_stop_hours
        
        # 追踪止损状态
        self.trailing_stops: Dict[str, float] = {}
        self.highest_prices: Dict[str, float] = {}
    
    def calculate_initial_stop(
        self,
        entry_price: float,
        side: str,
        atr: float = None
    ) -> Dict[str, float]:
        """
        计算初始止损价格
        
        Args:
            entry_price: 入场价格
            side: 'long' 或 'short'
            atr: ATR 值 (可选)
            
        Returns:
            各类止损价格
        """
        stops = {}
        
        if side == 'long':
            # 固定止损
            stops['fixed'] = entry_price * (1 - self.fixed_stop_pct)
            
            # ATR 止损
            if atr:
                stops['atr'] = entry_price - self.atr_multiplier * atr
            
            # 追踪止损初始值
            stops['trailing'] = entry_price * (1 - self.trailing_stop_pct)
            
            # 推荐止损 (取最高的)
            stops['recommended'] = max(v for v in stops.values())
            
        else:  # short
            stops['fixed'] = entry_price * (1 + self.fixed_stop_pct)
            
            if atr:
                stops['atr'] = entry_price + self.atr_multiplier * atr
            
            stops['trailing'] = entry_price * (1 + self.trailing_stop_pct)
            stops['recommended'] = min(v for v in stops.values())
        
        return stops
    
    def update_trailing_stop(
        self,
        trade_id: str,
        current_price: float,
        side: str
    ) -> float:
        """
        更新追踪止损
        
        Args:
            trade_id: 交易ID
            current_price: 当前价格
            side: 交易方向
            
        Returns:
            新的追踪止损价格
        """
        if trade_id not in self.trailing_stops:
            # 初始化
            if side == 'long':
                self.trailing_stops[trade_id] = current_price * (1 - self.trailing_stop_pct)
                self.highest_prices[trade_id] = current_price
            else:
                self.trailing_stops[trade_id] = current_price * (1 + self.trailing_stop_pct)
                self.highest_prices[trade_id] = current_price
            return self.trailing_stops[trade_id]
        
        if side == 'long':
            # 更新最高价
            if current_price > self.highest_prices[trade_id]:
                self.highest_prices[trade_id] = current_price
                new_stop = current_price * (1 - self.trailing_stop_pct)
                self.trailing_stops[trade_id] = max(self.trailing_stops[trade_id], new_stop)
        else:
            # 空单: 更新最低价
            if current_price < self.highest_prices[trade_id]:
                self.highest_prices[trade_id] = current_price
                new_stop = current_price * (1 + self.trailing_stop_pct)
                self.trailing_stops[trade_id] = min(self.trailing_stops[trade_id], new_stop)
        
        return self.trailing_stops[trade_id]
    
    def check_stop_triggered(
        self,
        trade_id: str,
        current_price: float,
        side: str,
        entry_price: float,
        entry_time: datetime
    ) -> Optional[str]:
        """
        检查止损是否触发
        
        Returns:
            触发类型或 None
        """
        # 更新追踪止损
        trailing_stop = self.update_trailing_stop(trade_id, current_price, side)
        
        if side == 'long':
            if current_price <= trailing_stop:
                return 'trailing_stop'
            if current_price <= entry_price * (1 - self.fixed_stop_pct):
                return 'fixed_stop'
        else:
            if current_price >= trailing_stop:
                return 'trailing_stop'
            if current_price >= entry_price * (1 + self.fixed_stop_pct):
                return 'fixed_stop'
        
        # 时间止损
        if (datetime.now() - entry_time).total_seconds() > self.time_stop_hours * 3600:
            return 'time_stop'
        
        return None
    
    def clear_trade(self, trade_id: str):
        """清除交易的止损记录"""
        self.trailing_stops.pop(trade_id, None)
        self.highest_prices.pop(trade_id, None)


# ============================================
# 回撤控制器
# ============================================

class DrawdownController:
    """
    回撤控制器
    
    功能:
    - 实时回撤监控
    - 多级预警
    - 熔断机制
    """
    
    def __init__(self, limits: RiskLimits):
        self.limits = limits
        self.equity_history: deque = deque(maxlen=10000)
        self.peak_equity = 0
        self.current_equity = 0
        self.trading_enabled = True
        self.last_warning_time = None
        self.event_callbacks: List[Callable] = []
    
    def subscribe(self, callback: Callable):
        """订阅风险事件"""
        self.event_callbacks.append(callback)
    
    def _emit_event(self, event: RiskEvent):
        """发送事件"""
        for callback in self.event_callbacks:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"事件回调错误: {e}")
    
    def update(self, equity: float, timestamp: datetime = None) -> Dict:
        """
        更新权益并检查回撤
        
        Args:
            equity: 当前权益
            timestamp: 时间戳
            
        Returns:
            检查结果
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        self.current_equity = equity
        self.equity_history.append({'timestamp': timestamp, 'equity': equity})
        
        # 更新峰值
        if equity > self.peak_equity:
            self.peak_equity = equity
        
        # 计算回撤
        if self.peak_equity > 0:
            current_drawdown = (self.peak_equity - equity) / self.peak_equity
        else:
            current_drawdown = 0
        
        result = {
            'drawdown': current_drawdown,
            'peak': self.peak_equity,
            'current': equity,
            'trading_enabled': self.trading_enabled
        }
        
        # 检查预警级别
        warning_threshold = self.limits.max_drawdown * 0.6
        critical_threshold = self.limits.max_drawdown * 0.8
        
        if current_drawdown >= self.limits.max_drawdown:
            # 熔断
            self.trading_enabled = False
            event = RiskEvent(
                event_type=RiskEventType.DRAWDOWN_BREACH,
                severity='critical',
                message=f'回撤触及熔断线: {current_drawdown:.1%}',
                data=result
            )
            self._emit_event(event)
            result['action'] = 'CIRCUIT_BREAKER'
            
        elif current_drawdown >= critical_threshold:
            # 严重警告
            if self._should_warn():
                event = RiskEvent(
                    event_type=RiskEventType.DRAWDOWN_ALERT,
                    severity='critical',
                    message=f'回撤严重警告: {current_drawdown:.1%}',
                    data=result
                )
                self._emit_event(event)
            result['action'] = 'REDUCE_POSITION'
            
        elif current_drawdown >= warning_threshold:
            # 一般警告
            if self._should_warn():
                event = RiskEvent(
                    event_type=RiskEventType.DRAWDOWN_ALERT,
                    severity='warning',
                    message=f'回撤预警: {current_drawdown:.1%}',
                    data=result
                )
                self._emit_event(event)
            result['action'] = 'WARNING'
        else:
            result['action'] = 'NORMAL'
        
        return result
    
    def _should_warn(self) -> bool:
        """检查是否应该发送警告 (防止刷屏)"""
        now = datetime.now()
        if self.last_warning_time is None:
            self.last_warning_time = now
            return True
        
        if (now - self.last_warning_time).total_seconds() > 300:  # 5分钟间隔
            self.last_warning_time = now
            return True
        
        return False
    
    def reset_circuit_breaker(self):
        """重置熔断"""
        self.trading_enabled = True
        self.peak_equity = self.current_equity
        logger.info("熔断已重置")
    
    def get_daily_pnl(self) -> float:
        """获取今日盈亏"""
        now = datetime.now()
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        
        today_data = [
            e for e in self.equity_history
            if e['timestamp'] >= today_start
        ]
        
        if len(today_data) < 2:
            return 0
        
        return (today_data[-1]['equity'] - today_data[0]['equity']) / today_data[0]['equity']


# ============================================
# 统一风险管理器
# ============================================

class UnifiedRiskManager:
    """
    统一风险管理器
    
    整合所有风控组件
    """
    
    def __init__(self, limits: RiskLimits = None):
        self.limits = limits or RiskLimits()
        
        # 初始化组件
        self.position_manager = PositionManager(self.limits)
        self.stop_loss_manager = StopLossManager()
        self.drawdown_controller = DrawdownController(self.limits)
        
        # 状态
        self.open_positions: Dict[str, Dict] = {}
        self.risk_events: List[RiskEvent] = []
    
    def can_open_trade(self, symbol: str, side: str, amount: float, account_balance: float) -> Tuple[bool, str]:
        """
        检查是否可以开仓
        
        Returns:
            (是否允许, 原因)
        """
        # 检查熔断
        if not self.drawdown_controller.trading_enabled:
            return False, "熔断中，禁止开仓"
        
        # 检查持仓数量
        if len(self.open_positions) >= self.limits.max_open_trades:
            return False, f"已达最大持仓数 {self.limits.max_open_trades}"
        
        # 检查仓位大小
        position_pct = amount / account_balance
        if position_pct > self.limits.max_single_trade:
            return False, f"仓位 {position_pct:.1%} 超过限制 {self.limits.max_single_trade:.1%}"
        
        # 检查总仓位
        total_position = sum(p.get('amount', 0) for p in self.open_positions.values())
        if (total_position + amount) / account_balance > self.limits.max_position_size:
            return False, "总仓位超过限制"
        
        # 检查今日亏损
        daily_pnl = self.drawdown_controller.get_daily_pnl()
        if daily_pnl <= -self.limits.max_daily_loss:
            return False, f"今日亏损 {daily_pnl:.1%} 达到限制"
        
        return True, "通过"
    
    def calculate_position(
        self,
        account_balance: float,
        signal_confidence: float,
        entry_price: float,
        stop_loss_price: float
    ) -> float:
        """计算建议仓位"""
        return self.position_manager.calculate_position_size(
            account_balance, signal_confidence, entry_price, stop_loss_price
        )
    
    def get_stop_loss(
        self,
        entry_price: float,
        side: str,
        atr: float = None
    ) -> Dict[str, float]:
        """获取止损价格"""
        return self.stop_loss_manager.calculate_initial_stop(entry_price, side, atr)
    
    def update_equity(self, equity: float) -> Dict:
        """更新权益"""
        return self.drawdown_controller.update(equity)
    
    def register_trade(self, trade_id: str, trade_info: Dict):
        """注册交易"""
        self.open_positions[trade_id] = trade_info
    
    def close_trade(self, trade_id: str, pnl: float, pnl_pct: float):
        """关闭交易"""
        if trade_id in self.open_positions:
            del self.open_positions[trade_id]
        
        self.position_manager.record_trade(pnl, pnl_pct)
        self.stop_loss_manager.clear_trade(trade_id)
    
    def get_risk_summary(self) -> Dict:
        """获取风险摘要"""
        return {
            'trading_enabled': self.drawdown_controller.trading_enabled,
            'current_drawdown': (self.drawdown_controller.peak_equity - self.drawdown_controller.current_equity) / self.drawdown_controller.peak_equity if self.drawdown_controller.peak_equity > 0 else 0,
            'open_positions': len(self.open_positions),
            'max_positions': self.limits.max_open_trades,
            'daily_pnl': self.drawdown_controller.get_daily_pnl(),
            'trade_stats': self.position_manager._get_trade_stats()
        }


# 导出便捷函数
def create_risk_manager(config: Dict = None) -> UnifiedRiskManager:
    """创建风险管理器"""
    limits = RiskLimits()
    if config:
        for key, value in config.items():
            if hasattr(limits, key):
                setattr(limits, key, value)
    
    return UnifiedRiskManager(limits)
