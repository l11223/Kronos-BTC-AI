"""
Kronos Pro 6.0 - K线图生成器
用于生成供 FinLLaVA 分析的 K 线图
"""

import os
import logging
from typing import Optional, Tuple
from pathlib import Path
from datetime import datetime
import io

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import mplfinance as mpf
    HAS_MPLFINANCE = True
except ImportError:
    HAS_MPLFINANCE = False
    logger.warning("mplfinance 未安装，K线图生成不可用")

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


class ChartImageGenerator:
    """
    K线图图片生成器
    
    生成用于多模态分析的K线图
    支持多种样式和技术指标叠加
    """
    
    STYLES = {
        'default': 'yahoo',
        'dark': 'nightclouds',
        'classic': 'classic',
        'binance': 'binance'
    }
    
    def __init__(
        self,
        style: str = 'default',
        figsize: Tuple[int, int] = (12, 8),
        dpi: int = 150,
        output_dir: str = './charts'
    ):
        """
        初始化图表生成器
        
        Args:
            style: 图表样式
            figsize: 图像尺寸
            dpi: 分辨率
            output_dir: 输出目录
        """
        self.style = self.STYLES.get(style, style)
        self.figsize = figsize
        self.dpi = dpi
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate(
        self,
        df: pd.DataFrame,
        title: str = None,
        show_volume: bool = True,
        show_ma: bool = True,
        ma_periods: list = None,
        save_path: str = None,
        return_image: bool = False
    ):
        """
        生成K线图
        
        Args:
            df: DataFrame with columns: open, high, low, close, volume
            title: 图表标题
            show_volume: 是否显示成交量
            show_ma: 是否显示均线
            ma_periods: 均线周期列表
            save_path: 保存路径
            return_image: 是否返回PIL Image对象
            
        Returns:
            保存路径或PIL Image对象
        """
        if not HAS_MPLFINANCE:
            raise ImportError("请安装 mplfinance: pip install mplfinance")
        
        # 准备数据
        df_plot = self._prepare_data(df)
        
        if len(df_plot) == 0:
            raise ValueError("数据为空")
        
        # 配置均线
        if ma_periods is None:
            ma_periods = [7, 25, 99]
        
        # 准备附加图
        add_plots = []
        
        # 添加均线
        if show_ma:
            colors = ['blue', 'orange', 'purple']
            for i, period in enumerate(ma_periods):
                if len(df_plot) >= period:
                    ma = df_plot['Close'].rolling(period).mean()
                    add_plots.append(mpf.make_addplot(
                        ma,
                        color=colors[i % len(colors)],
                        width=1
                    ))
        
        # 设置样式
        mc = mpf.make_marketcolors(
            up='green', down='red',
            edge='inherit',
            volume='in'
        )
        style = mpf.make_mpf_style(
            base_mpf_style=self.style,
            marketcolors=mc,
            gridstyle=':'
        )
        
        # 生成保存路径
        if save_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = self.output_dir / f"chart_{timestamp}.png"
        else:
            save_path = Path(save_path)
        
        # 绘制图表
        kwargs = {
            'type': 'candle',
            'style': style,
            'title': title or '',
            'figsize': self.figsize,
            'volume': show_volume and 'Volume' in df_plot.columns,
            'savefig': dict(fname=str(save_path), dpi=self.dpi, bbox_inches='tight')
        }
        
        if add_plots:
            kwargs['addplot'] = add_plots
        
        mpf.plot(df_plot, **kwargs)
        plt.close('all')
        
        logger.info(f"K线图已保存: {save_path}")
        
        if return_image and HAS_PIL:
            return Image.open(save_path)
        
        return str(save_path)
    
    def generate_to_buffer(
        self,
        df: pd.DataFrame,
        **kwargs
    ) -> bytes:
        """
        生成K线图到内存缓冲区
        
        Returns:
            PNG图像的字节数据
        """
        if not HAS_MPLFINANCE:
            raise ImportError("请安装 mplfinance")
        
        df_plot = self._prepare_data(df)
        
        # 设置样式
        mc = mpf.make_marketcolors(up='green', down='red', edge='inherit', volume='in')
        style = mpf.make_mpf_style(base_mpf_style=self.style, marketcolors=mc)
        
        # 绘制到缓冲区
        buf = io.BytesIO()
        
        fig, axes = mpf.plot(
            df_plot,
            type='candle',
            style=style,
            figsize=self.figsize,
            volume=kwargs.get('show_volume', True) and 'Volume' in df_plot.columns,
            returnfig=True
        )
        
        fig.savefig(buf, format='png', dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        
        buf.seek(0)
        return buf.getvalue()
    
    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        准备数据格式
        
        mplfinance 要求:
        - DatetimeIndex
        - 列名: Open, High, Low, Close, Volume
        """
        df_plot = df.copy()
        
        # 处理时间索引
        if 'timestamps' in df_plot.columns:
            df_plot['timestamps'] = pd.to_datetime(df_plot['timestamps'])
            df_plot.set_index('timestamps', inplace=True)
        elif not isinstance(df_plot.index, pd.DatetimeIndex):
            df_plot.index = pd.to_datetime(df_plot.index)
        
        # 标准化列名
        column_map = {
            'open': 'Open',
            'high': 'High',
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume'
        }
        
        df_plot.rename(columns={k: v for k, v in column_map.items() if k in df_plot.columns}, inplace=True)
        
        # 确保必要列存在
        required = ['Open', 'High', 'Low', 'Close']
        for col in required:
            if col not in df_plot.columns:
                raise ValueError(f"缺少必要列: {col}")
        
        # 添加Volume列如果不存在
        if 'Volume' not in df_plot.columns:
            df_plot['Volume'] = 0
        
        return df_plot[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
    
    def generate_with_indicators(
        self,
        df: pd.DataFrame,
        indicators: list = None,
        save_path: str = None
    ):
        """
        生成带技术指标的K线图
        
        Args:
            df: 数据
            indicators: 指标列表 ['rsi', 'macd', 'bb', 'atr']
            save_path: 保存路径
        """
        if not HAS_MPLFINANCE or not HAS_MPL:
            raise ImportError("请安装 mplfinance 和 matplotlib")
        
        df_plot = self._prepare_data(df)
        close = df_plot['Close']
        
        if indicators is None:
            indicators = ['macd', 'rsi']
        
        add_plots = []
        panel_count = 1  # 0 是主图
        
        # RSI
        if 'rsi' in indicators:
            rsi = self._calculate_rsi(close, 14)
            add_plots.append(mpf.make_addplot(
                rsi, panel=panel_count, color='purple', ylabel='RSI'
            ))
            # 超买超卖线
            add_plots.append(mpf.make_addplot(
                pd.Series([70] * len(rsi), index=rsi.index),
                panel=panel_count, color='red', linestyle='--', width=0.5
            ))
            add_plots.append(mpf.make_addplot(
                pd.Series([30] * len(rsi), index=rsi.index),
                panel=panel_count, color='green', linestyle='--', width=0.5
            ))
            panel_count += 1
        
        # MACD
        if 'macd' in indicators:
            macd, signal, hist = self._calculate_macd(close)
            add_plots.append(mpf.make_addplot(
                macd, panel=panel_count, color='blue', ylabel='MACD'
            ))
            add_plots.append(mpf.make_addplot(
                signal, panel=panel_count, color='orange'
            ))
            colors = ['green' if v >= 0 else 'red' for v in hist]
            add_plots.append(mpf.make_addplot(
                hist, panel=panel_count, type='bar', color=colors
            ))
            panel_count += 1
        
        # 布林带
        if 'bb' in indicators:
            bb_mid, bb_upper, bb_lower = self._calculate_bollinger(close)
            add_plots.append(mpf.make_addplot(bb_mid, color='blue', width=1))
            add_plots.append(mpf.make_addplot(bb_upper, color='gray', width=0.7))
            add_plots.append(mpf.make_addplot(bb_lower, color='gray', width=0.7))
        
        # 设置样式
        mc = mpf.make_marketcolors(up='green', down='red', edge='inherit', volume='in')
        style = mpf.make_mpf_style(base_mpf_style=self.style, marketcolors=mc, gridstyle=':')
        
        # 保存路径
        if save_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = self.output_dir / f"chart_indicators_{timestamp}.png"
        
        # 绘制
        mpf.plot(
            df_plot,
            type='candle',
            style=style,
            addplot=add_plots if add_plots else None,
            volume=True,
            figsize=(14, 10),
            savefig=dict(fname=str(save_path), dpi=self.dpi, bbox_inches='tight')
        )
        plt.close('all')
        
        logger.info(f"指标K线图已保存: {save_path}")
        return str(save_path)
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """计算RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))
    
    def _calculate_macd(
        self,
        prices: pd.Series,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """计算MACD"""
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        histogram = macd - signal_line
        return macd, signal_line, histogram
    
    def _calculate_bollinger(
        self,
        prices: pd.Series,
        period: int = 20,
        std_dev: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """计算布林带"""
        mid = prices.rolling(period).mean()
        std = prices.rolling(period).std()
        upper = mid + std_dev * std
        lower = mid - std_dev * std
        return mid, upper, lower
