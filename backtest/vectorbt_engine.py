"""
Kronos BTC 终极预测系统 - VectorBT 回测引擎
向量化回测，比事件驱动快 100x
"""

import logging
from typing import Dict, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import vectorbt as vbt
    HAS_VBT = True
except ImportError:
    HAS_VBT = False
    logger.warning("vectorbt 未安装，回测功能受限")


class BacktestEngine:
    """
    专业回测引擎
    
    功能:
    - 向量化回测 (高速)
    - 支持手续费和滑点
    - 完整的统计指标
    - 可视化报告
    """
    
    def __init__(
        self,
        initial_cash: float = 10000,
        fee_rate: float = 0.001,
        slippage: float = 0.0005
    ):
        """
        初始化
        
        Args:
            initial_cash: 初始资金
            fee_rate: 手续费率
            slippage: 滑点
        """
        self.initial_cash = initial_cash
        self.fee_rate = fee_rate
        self.slippage = slippage
    
    def run(
        self,
        prices: pd.Series,
        entries: pd.Series,
        exits: pd.Series
    ) -> Dict:
        """
        运行回测
        
        Args:
            prices: 价格序列
            entries: 入场信号 (布尔序列)
            exits: 出场信号 (布尔序列)
            
        Returns:
            回测结果字典
        """
        if not HAS_VBT:
            return self._simple_backtest(prices, entries, exits)
        
        try:
            # 创建投资组合
            portfolio = vbt.Portfolio.from_signals(
                close=prices,
                entries=entries,
                exits=exits,
                init_cash=self.initial_cash,
                fees=self.fee_rate,
                slippage=self.slippage,
                freq='1H'
            )
            
            # 提取统计
            stats = portfolio.stats()
            
            return {
                'total_return': stats.get('Total Return [%]', 0),
                'sharpe_ratio': stats.get('Sharpe Ratio', 0),
                'max_drawdown': stats.get('Max Drawdown [%]', 0),
                'win_rate': stats.get('Win Rate [%]', 0),
                'profit_factor': stats.get('Profit Factor', 0),
                'total_trades': stats.get('Total Trades', 0),
                'avg_trade': stats.get('Avg Trade [%]', 0),
                'final_value': stats.get('End Value', self.initial_cash),
                'portfolio': portfolio,
                'stats': stats
            }
            
        except Exception as e:
            logger.error(f"VectorBT 回测失败: {e}")
            return self._simple_backtest(prices, entries, exits)
    
    def _simple_backtest(
        self,
        prices: pd.Series,
        entries: pd.Series,
        exits: pd.Series
    ) -> Dict:
        """简单回测 (不依赖 VectorBT)"""
        logger.info("使用简单回测引擎")
        
        cash = self.initial_cash
        position = 0
        trades = []
        equity_curve = [cash]
        entry_price = 0
        
        for i in range(len(prices)):
            price = prices.iloc[i]
            
            # 入场
            if entries.iloc[i] and position == 0:
                # 扣除手续费和滑点
                actual_price = price * (1 + self.slippage)
                position = cash * (1 - self.fee_rate) / actual_price
                entry_price = actual_price
                cash = 0
            
            # 出场
            elif exits.iloc[i] and position > 0:
                actual_price = price * (1 - self.slippage)
                cash = position * actual_price * (1 - self.fee_rate)
                
                # 记录交易
                pnl_pct = (actual_price / entry_price - 1) * 100
                trades.append({
                    'entry_price': entry_price,
                    'exit_price': actual_price,
                    'pnl_pct': pnl_pct
                })
                
                position = 0
                entry_price = 0
            
            # 更新权益
            current_value = cash + position * price
            equity_curve.append(current_value)
        
        # 计算统计
        equity = np.array(equity_curve)
        returns = np.diff(equity) / equity[:-1]
        
        total_return = (equity[-1] / equity[0] - 1) * 100
        
        if len(returns) > 0 and np.std(returns) > 0:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252 * 24)
        else:
            sharpe = 0
        
        # 最大回撤
        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity) / peak
        max_dd = np.max(drawdown) * 100
        
        # 胜率
        if trades:
            wins = sum(1 for t in trades if t['pnl_pct'] > 0)
            win_rate = wins / len(trades) * 100
        else:
            win_rate = 0
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_dd,
            'win_rate': win_rate,
            'profit_factor': 0,
            'total_trades': len(trades),
            'avg_trade': np.mean([t['pnl_pct'] for t in trades]) if trades else 0,
            'final_value': equity[-1],
            'equity_curve': equity,
            'trades': trades
        }
    
    def run_from_signals(
        self,
        df: pd.DataFrame,
        signal_col: str = 'signal'
    ) -> Dict:
        """
        从信号列运行回测
        
        Args:
            df: 包含价格和信号的 DataFrame
            signal_col: 信号列名 (1=做多, -1=做空, 0=平仓)
            
        Returns:
            回测结果
        """
        prices = df['close']
        signals = df[signal_col]
        
        # 生成入场出场信号
        entries = (signals == 1) & (signals.shift(1) != 1)
        exits = (signals != 1) & (signals.shift(1) == 1)
        
        return self.run(prices, entries, exits)
    
    def generate_report(self, result: Dict) -> str:
        """生成文字报告"""
        report = f"""
========================================
        回测报告
========================================
总收益率:     {result.get('total_return', 0):.2f}%
夏普比率:     {result.get('sharpe_ratio', 0):.2f}
最大回撤:     {result.get('max_drawdown', 0):.2f}%
胜率:         {result.get('win_rate', 0):.2f}%
总交易次数:   {result.get('total_trades', 0)}
平均每笔:     {result.get('avg_trade', 0):.2f}%
最终资金:     ${result.get('final_value', 0):,.2f}
========================================
"""
        return report
