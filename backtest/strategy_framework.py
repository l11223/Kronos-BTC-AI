"""
Kronos BTC 终极预测系统 - 策略框架 v2.0
参考 Freqtrade 架构设计
"""

import logging
from typing import Dict, List, Optional, Callable, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ============================================
# 策略基类
# ============================================

class SignalType(Enum):
    """信号类型"""
    ENTER_LONG = "enter_long"
    EXIT_LONG = "exit_long"
    ENTER_SHORT = "enter_short"
    EXIT_SHORT = "exit_short"


@dataclass
class Trade:
    """交易记录"""
    id: str
    symbol: str
    side: str  # 'long' or 'short'
    entry_price: float
    entry_time: datetime
    amount: float
    stop_loss: float
    take_profit: float
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    status: str = "open"  # 'open', 'closed', 'stopped'
    
    def close(self, exit_price: float, exit_time: datetime, reason: str = "signal"):
        """关闭交易"""
        self.exit_price = exit_price
        self.exit_time = exit_time
        
        if self.side == 'long':
            self.pnl_pct = (exit_price / self.entry_price - 1) * 100
        else:
            self.pnl_pct = (self.entry_price / exit_price - 1) * 100
        
        self.pnl = self.amount * self.pnl_pct / 100
        self.status = reason


@dataclass
class StrategyConfig:
    """策略配置"""
    name: str = "BaseStrategy"
    
    # ROI 设置 (分钟: 收益率)
    minimal_roi: Dict[int, float] = field(default_factory=lambda: {
        0: 0.10,    # 0分钟后目标10%
        30: 0.05,   # 30分钟后目标5%
        60: 0.02,   # 60分钟后目标2%
        120: 0.01   # 120分钟后目标1%
    })
    
    # 止损设置
    stoploss: float = -0.10  # 10% 止损
    trailing_stop: bool = True
    trailing_stop_positive: float = 0.02  # 2% 盈利后启动追踪
    trailing_stop_positive_offset: float = 0.03  # 追踪止损偏移
    
    # 仓位设置
    stake_amount: float = 100  # 每笔交易金额
    max_open_trades: int = 3
    
    # 时间框架
    timeframe: str = "1h"


class IStrategy(ABC):
    """
    策略接口
    
    参考 Freqtrade 设计:
    1. populate_indicators - 计算指标
    2. populate_entry_trend - 生成入场信号
    3. populate_exit_trend - 生成出场信号
    4. custom_stoploss - 自定义止损
    5. custom_stake_amount - 自定义仓位
    """
    
    def __init__(self, config: StrategyConfig = None):
        self.config = config or StrategyConfig()
    
    @abstractmethod
    def populate_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """
        计算技术指标
        
        Args:
            dataframe: OHLCV 数据
            
        Returns:
            添加指标后的 DataFrame
        """
        pass
    
    @abstractmethod
    def populate_entry_trend(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """
        生成入场信号
        
        设置 dataframe['enter_long'] = 1 表示做多
        设置 dataframe['enter_short'] = 1 表示做空
        """
        pass
    
    @abstractmethod
    def populate_exit_trend(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """
        生成出场信号
        
        设置 dataframe['exit_long'] = 1 表示平多
        设置 dataframe['exit_short'] = 1 表示平空
        """
        pass
    
    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float
    ) -> float:
        """
        自定义止损逻辑
        
        Returns:
            新的止损比例 (负数)
        """
        # 默认追踪止损逻辑
        if self.config.trailing_stop and current_profit > self.config.trailing_stop_positive:
            return -(self.config.trailing_stop_positive_offset)
        
        return self.config.stoploss
    
    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: float,
        max_stake: float
    ) -> float:
        """
        自定义仓位大小
        
        Returns:
            实际仓位金额
        """
        return min(max(proposed_stake, min_stake), max_stake)
    
    def should_exit(
        self,
        trade: Trade,
        current_rate: float,
        current_time: datetime
    ) -> Tuple[bool, str]:
        """
        检查是否应该出场
        
        Returns:
            (是否出场, 原因)
        """
        # 计算当前利润
        if trade.side == 'long':
            current_profit = (current_rate / trade.entry_price - 1)
        else:
            current_profit = (trade.entry_price / current_rate - 1)
        
        # 检查止损
        stoploss = self.custom_stoploss(
            trade.symbol, trade, current_time, current_rate, current_profit
        )
        if current_profit <= stoploss:
            return True, "stoploss"
        
        # 检查止盈 (ROI)
        trade_duration = (current_time - trade.entry_time).total_seconds() / 60
        for minutes, roi in sorted(self.config.minimal_roi.items()):
            if trade_duration >= minutes and current_profit >= roi:
                return True, "roi"
        
        return False, ""


# ============================================
# 示例策略: RSI + MACD
# ============================================

class RSIMACDStrategy(IStrategy):
    """
    RSI + MACD 组合策略
    
    入场条件:
    - RSI 超卖 + MACD 金叉 -> 做多
    - RSI 超买 + MACD 死叉 -> 做空
    
    出场条件:
    - RSI 反转 或 追踪止损触发
    """
    
    def __init__(self, config: StrategyConfig = None):
        super().__init__(config)
        
        # 策略参数
        self.rsi_period = 14
        self.rsi_oversold = 30
        self.rsi_overbought = 70
        self.macd_fast = 12
        self.macd_slow = 26
        self.macd_signal = 9
    
    def populate_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """计算指标"""
        df = dataframe.copy()
        close = df['close']
        
        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(self.rsi_period).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        ema_fast = close.ewm(span=self.macd_fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.macd_slow, adjust=False).mean()
        df['macd'] = ema_fast - ema_slow
        df['macd_signal'] = df['macd'].ewm(span=self.macd_signal, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # 布林带
        df['bb_mid'] = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        df['bb_upper'] = df['bb_mid'] + 2 * bb_std
        df['bb_lower'] = df['bb_mid'] - 2 * bb_std
        
        # 成交量
        df['volume_sma'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / (df['volume_sma'] + 1e-10)
        
        return df
    
    def populate_entry_trend(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """生成入场信号"""
        df = dataframe.copy()
        
        # 初始化信号列
        df['enter_long'] = 0
        df['enter_short'] = 0
        
        # 做多条件
        long_condition = (
            (df['rsi'] < self.rsi_oversold) &  # RSI 超卖
            (df['macd_hist'] > 0) &  # MACD 在零线上方
            (df['macd_hist'].shift(1) <= 0) &  # MACD 金叉
            (df['close'] < df['bb_lower'] * 1.01)  # 接近布林下轨
        )
        df.loc[long_condition, 'enter_long'] = 1
        
        # 做空条件
        short_condition = (
            (df['rsi'] > self.rsi_overbought) &  # RSI 超买
            (df['macd_hist'] < 0) &  # MACD 在零线下方
            (df['macd_hist'].shift(1) >= 0) &  # MACD 死叉
            (df['close'] > df['bb_upper'] * 0.99)  # 接近布林上轨
        )
        df.loc[short_condition, 'enter_short'] = 1
        
        return df
    
    def populate_exit_trend(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """生成出场信号"""
        df = dataframe.copy()
        
        # 初始化信号列
        df['exit_long'] = 0
        df['exit_short'] = 0
        
        # 平多条件
        exit_long_condition = (
            (df['rsi'] > self.rsi_overbought) |  # RSI 超买
            ((df['macd_hist'] < 0) & (df['macd_hist'].shift(1) >= 0))  # MACD 死叉
        )
        df.loc[exit_long_condition, 'exit_long'] = 1
        
        # 平空条件
        exit_short_condition = (
            (df['rsi'] < self.rsi_oversold) |  # RSI 超卖
            ((df['macd_hist'] > 0) & (df['macd_hist'].shift(1) <= 0))  # MACD 金叉
        )
        df.loc[exit_short_condition, 'exit_short'] = 1
        
        return df


# ============================================
# AI 策略: 使用 Kronos 预测信号
# ============================================

class KronosAIStrategy(IStrategy):
    """
    Kronos AI 策略
    
    使用六维融合预测系统生成交易信号
    """
    
    def __init__(self, config: StrategyConfig = None, predictor=None):
        super().__init__(config)
        self.predictor = predictor
        self.min_confidence = 0.5
    
    def set_predictor(self, predictor):
        """设置预测器"""
        self.predictor = predictor
    
    def populate_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """计算基础指标"""
        df = dataframe.copy()
        
        # 基础均线
        df['sma_20'] = df['close'].rolling(20).mean()
        df['sma_50'] = df['close'].rolling(50).mean()
        
        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # ATR
        tr1 = df['high'] - df['low']
        tr2 = (df['high'] - df['close'].shift(1)).abs()
        tr3 = (df['low'] - df['close'].shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df['atr'] = tr.rolling(14).mean()
        
        # AI 预测信号 (在回测中逐步计算)
        df['ai_signal'] = 0
        df['ai_confidence'] = 0.0
        
        return df
    
    def populate_entry_trend(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """生成 AI 驱动的入场信号"""
        df = dataframe.copy()
        
        df['enter_long'] = 0
        df['enter_short'] = 0
        
        # 如果有预测器，使用 AI 信号
        if self.predictor is not None:
            for i in range(100, len(df)):
                if i % 24 == 0:  # 每24小时重新预测
                    try:
                        chunk = df.iloc[:i].copy()
                        result = self.predictor.quick_predict(chunk)
                        
                        df.loc[df.index[i], 'ai_signal'] = 1 if result['direction'] == 'long' else (-1 if result['direction'] == 'short' else 0)
                        df.loc[df.index[i], 'ai_confidence'] = result['confidence']
                        
                    except Exception as e:
                        logger.warning(f"AI 预测失败: {e}")
        
        # 入场逻辑
        df.loc[
            (df['ai_signal'] == 1) & (df['ai_confidence'] > self.min_confidence),
            'enter_long'
        ] = 1
        
        df.loc[
            (df['ai_signal'] == -1) & (df['ai_confidence'] > self.min_confidence),
            'enter_short'
        ] = 1
        
        return df
    
    def populate_exit_trend(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """生成出场信号"""
        df = dataframe.copy()
        
        df['exit_long'] = 0
        df['exit_short'] = 0
        
        # 信号反转时出场
        df.loc[df['ai_signal'] == -1, 'exit_long'] = 1
        df.loc[df['ai_signal'] == 1, 'exit_short'] = 1
        
        return df


# ============================================
# 策略回测引擎
# ============================================

class StrategyBacktester:
    """
    策略回测引擎
    
    功能:
    - 事件驱动回测
    - 支持多种策略
    - 详细的交易记录
    - 性能统计
    """
    
    def __init__(
        self,
        strategy: IStrategy,
        initial_capital: float = 10000,
        fee_rate: float = 0.001,
        slippage: float = 0.0005
    ):
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.fee_rate = fee_rate
        self.slippage = slippage
        
        self.trades: List[Trade] = []
        self.equity_curve = [initial_capital]
        self.cash = initial_capital
        self.open_trades: List[Trade] = []
    
    def run(self, data: pd.DataFrame) -> Dict:
        """
        运行回测
        
        Args:
            data: OHLCV 数据
            
        Returns:
            回测结果
        """
        # 计算指标
        df = self.strategy.populate_indicators(data)
        df = self.strategy.populate_entry_trend(df)
        df = self.strategy.populate_exit_trend(df)
        
        # 重置状态
        self.trades = []
        self.equity_curve = [self.initial_capital]
        self.cash = self.initial_capital
        self.open_trades = []
        
        trade_id = 0
        
        # 遍历每根K线
        for i in range(1, len(df)):
            row = df.iloc[i]
            prev_row = df.iloc[i-1]
            current_time = row['timestamps'] if 'timestamps' in df.columns else datetime.now()
            current_price = row['close']
            
            # 检查出场
            for trade in self.open_trades[:]:
                # 检查止损止盈
                should_exit, reason = self.strategy.should_exit(trade, current_price, current_time)
                
                # 检查信号出场
                if trade.side == 'long' and prev_row.get('exit_long', 0) == 1:
                    should_exit, reason = True, 'signal'
                elif trade.side == 'short' and prev_row.get('exit_short', 0) == 1:
                    should_exit, reason = True, 'signal'
                
                if should_exit:
                    # 计算滑点
                    exit_price = current_price * (1 - self.slippage if trade.side == 'long' else 1 + self.slippage)
                    
                    trade.close(exit_price, current_time, reason)
                    
                    # 计算手续费
                    fee = trade.amount * self.fee_rate
                    self.cash += trade.amount + trade.pnl - fee
                    
                    self.open_trades.remove(trade)
                    self.trades.append(trade)
            
            # 检查入场
            can_open = len(self.open_trades) < self.strategy.config.max_open_trades
            
            if can_open and prev_row.get('enter_long', 0) == 1:
                stake = self.strategy.custom_stake_amount(
                    'BTC/USDT', current_time, current_price,
                    self.strategy.config.stake_amount, 10, self.cash
                )
                
                if stake <= self.cash:
                    entry_price = current_price * (1 + self.slippage)
                    
                    trade = Trade(
                        id=f"trade_{trade_id}",
                        symbol='BTC/USDT',
                        side='long',
                        entry_price=entry_price,
                        entry_time=current_time,
                        amount=stake,
                        stop_loss=entry_price * (1 + self.strategy.config.stoploss),
                        take_profit=entry_price * 1.1
                    )
                    
                    self.cash -= stake + stake * self.fee_rate
                    self.open_trades.append(trade)
                    trade_id += 1
            
            elif can_open and prev_row.get('enter_short', 0) == 1:
                stake = self.strategy.custom_stake_amount(
                    'BTC/USDT', current_time, current_price,
                    self.strategy.config.stake_amount, 10, self.cash
                )
                
                if stake <= self.cash:
                    entry_price = current_price * (1 - self.slippage)
                    
                    trade = Trade(
                        id=f"trade_{trade_id}",
                        symbol='BTC/USDT',
                        side='short',
                        entry_price=entry_price,
                        entry_time=current_time,
                        amount=stake,
                        stop_loss=entry_price * (1 - self.strategy.config.stoploss),
                        take_profit=entry_price * 0.9
                    )
                    
                    self.cash -= stake + stake * self.fee_rate
                    self.open_trades.append(trade)
                    trade_id += 1
            
            # 更新权益曲线
            open_value = sum(
                t.amount * (1 + (current_price / t.entry_price - 1 if t.side == 'long' else t.entry_price / current_price - 1))
                for t in self.open_trades
            )
            self.equity_curve.append(self.cash + open_value)
        
        # 强制关闭所有持仓
        final_price = df['close'].iloc[-1]
        final_time = df['timestamps'].iloc[-1] if 'timestamps' in df.columns else datetime.now()
        
        for trade in self.open_trades:
            trade.close(final_price, final_time, 'end_of_data')
            self.trades.append(trade)
        
        return self._calculate_stats()
    
    def _calculate_stats(self) -> Dict:
        """计算统计数据"""
        if not self.trades:
            return {
                'total_trades': 0,
                'total_return': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0,
                'win_rate': 0
            }
        
        # 基础统计
        total_trades = len(self.trades)
        winning_trades = [t for t in self.trades if t.pnl and t.pnl > 0]
        losing_trades = [t for t in self.trades if t.pnl and t.pnl <= 0]
        
        win_rate = len(winning_trades) / total_trades * 100 if total_trades > 0 else 0
        
        # 收益统计
        equity = np.array(self.equity_curve)
        returns = np.diff(equity) / equity[:-1]
        
        total_return = (equity[-1] / equity[0] - 1) * 100
        
        # 夏普比率
        if len(returns) > 1 and np.std(returns) > 0:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252 * 24)
        else:
            sharpe = 0
        
        # 最大回撤
        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity) / peak
        max_drawdown = np.max(drawdown) * 100
        
        # 利润因子
        gross_profit = sum(t.pnl for t in winning_trades) if winning_trades else 0
        gross_loss = abs(sum(t.pnl for t in losing_trades)) if losing_trades else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        
        return {
            'total_trades': total_trades,
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': win_rate,
            'total_return': total_return,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'profit_factor': profit_factor,
            'avg_profit': np.mean([t.pnl for t in self.trades if t.pnl]) if self.trades else 0,
            'final_capital': self.equity_curve[-1],
            'equity_curve': self.equity_curve,
            'trades': [
                {
                    'id': t.id,
                    'side': t.side,
                    'entry_price': t.entry_price,
                    'exit_price': t.exit_price,
                    'pnl_pct': t.pnl_pct,
                    'status': t.status
                }
                for t in self.trades
            ]
        }
    
    def generate_report(self) -> str:
        """生成文字报告"""
        stats = self._calculate_stats()
        
        return f"""
========================================
        策略回测报告
========================================
策略名称:     {self.strategy.config.name}
初始资金:     ${self.initial_capital:,.2f}
最终资金:     ${stats['final_capital']:,.2f}

--- 交易统计 ---
总交易次数:   {stats['total_trades']}
盈利交易:     {stats['winning_trades']}
亏损交易:     {stats['losing_trades']}
胜率:         {stats['win_rate']:.1f}%

--- 收益统计 ---
总收益率:     {stats['total_return']:.2f}%
夏普比率:     {stats['sharpe_ratio']:.2f}
最大回撤:     {stats['max_drawdown']:.2f}%
利润因子:     {stats['profit_factor']:.2f}
平均每笔:     ${stats['avg_profit']:.2f}
========================================
"""
