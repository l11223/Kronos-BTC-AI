"""
Kronos Pro 6.0 - 加密货币历史数据下载器
支持断点续传、多币种并行下载、5年以上历史数据获取

使用 CCXT 从 Binance 获取数据
输出格式: timestamps, open, high, low, close, volume, amount
"""

import os
import sys
import time
import argparse
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict
import json
import logging

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    import ccxt
except ImportError:
    logger.error("请先安装 ccxt: pip install ccxt")
    sys.exit(1)


# 默认配置
DEFAULT_SYMBOLS = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT', 'XRP/USDT', 'ADA/USDT']
DEFAULT_TIMEFRAMES = ['1h', '4h', '1d']
DEFAULT_YEARS = 5  # 默认获取5年数据

# 时间框架对应的毫秒数
TIMEFRAME_MS = {
    '1m': 60 * 1000,
    '5m': 5 * 60 * 1000,
    '15m': 15 * 60 * 1000,
    '30m': 30 * 60 * 1000,
    '1h': 60 * 60 * 1000,
    '4h': 4 * 60 * 60 * 1000,
    '1d': 24 * 60 * 60 * 1000,
}


class CryptoDataDownloader:
    """加密货币历史数据下载器"""
    
    def __init__(
        self,
        output_dir: str = './data/raw',
        exchange_id: str = 'binance',
        rate_limit: int = 1200,  # 请求间隔 ms
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.progress_file = self.output_dir / 'download_progress.json'
        self.progress = self._load_progress()
        
        # 初始化交易所
        exchange_class = getattr(ccxt, exchange_id)
        self.exchange = exchange_class({
            'enableRateLimit': True,
            'rateLimit': rate_limit,
            'options': {
                'defaultType': 'spot',
            }
        })
        
        logger.info(f"初始化交易所: {exchange_id}")
        
    def _load_progress(self) -> Dict:
        """加载下载进度"""
        if self.progress_file.exists():
            with open(self.progress_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_progress(self):
        """保存下载进度"""
        with open(self.progress_file, 'w') as f:
            json.dump(self.progress, f, indent=2)
    
    def _get_progress_key(self, symbol: str, timeframe: str) -> str:
        """生成进度键"""
        return f"{symbol.replace('/', '_')}_{timeframe}"
    
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = '1h',
        since: Optional[int] = None,
        until: Optional[int] = None,
        limit: int = 1000
    ) -> pd.DataFrame:
        """
        获取OHLCV数据
        
        Args:
            symbol: 交易对 (e.g., 'BTC/USDT')
            timeframe: 时间周期 ('1m', '5m', '15m', '30m', '1h', '4h', '1d')
            since: 开始时间戳 (毫秒)
            until: 结束时间戳 (毫秒)
            limit: 每次请求的数据条数
            
        Returns:
            包含OHLCV数据的DataFrame
        """
        all_ohlcv = []
        progress_key = self._get_progress_key(symbol, timeframe)
        
        # 检查断点续传
        if progress_key in self.progress and since is None:
            since = self.progress[progress_key].get('last_timestamp')
            logger.info(f"断点续传: {symbol} {timeframe} 从 {datetime.fromtimestamp(since/1000)}")
        
        if since is None:
            # 默认从5年前开始
            since = int((datetime.now() - timedelta(days=365 * DEFAULT_YEARS)).timestamp() * 1000)
        
        if until is None:
            until = int(datetime.now().timestamp() * 1000)
        
        current_since = since
        total_bars = 0
        
        while current_since < until:
            try:
                ohlcv = self.exchange.fetch_ohlcv(
                    symbol,
                    timeframe=timeframe,
                    since=current_since,
                    limit=limit
                )
                
                if not ohlcv:
                    break
                
                all_ohlcv.extend(ohlcv)
                total_bars += len(ohlcv)
                
                # 更新进度
                last_timestamp = ohlcv[-1][0]
                current_since = last_timestamp + TIMEFRAME_MS.get(timeframe, 3600000)
                
                # 保存进度
                self.progress[progress_key] = {
                    'last_timestamp': last_timestamp,
                    'total_bars': total_bars,
                    'updated_at': datetime.now().isoformat()
                }
                self._save_progress()
                
                # 进度显示
                progress_pct = min(100, (current_since - since) / (until - since) * 100)
                logger.info(f"{symbol} {timeframe}: {total_bars} bars, {progress_pct:.1f}%")
                
                # 速率限制
                time.sleep(self.exchange.rateLimit / 1000)
                
            except ccxt.NetworkError as e:
                logger.warning(f"网络错误，等待重试: {e}")
                time.sleep(5)
                continue
            except ccxt.ExchangeError as e:
                logger.error(f"交易所错误: {e}")
                break
            except Exception as e:
                logger.error(f"未知错误: {e}")
                break
        
        if not all_ohlcv:
            return pd.DataFrame()
        
        # 转换为DataFrame
        df = pd.DataFrame(
            all_ohlcv,
            columns=['timestamps', 'open', 'high', 'low', 'close', 'volume']
        )
        
        # 时间戳转换
        df['timestamps'] = pd.to_datetime(df['timestamps'], unit='ms')
        
        # 计算成交额
        df['amount'] = df['volume'] * (df['open'] + df['high'] + df['low'] + df['close']) / 4
        
        # 去重并排序
        df = df.drop_duplicates(subset=['timestamps']).sort_values('timestamps').reset_index(drop=True)
        
        return df
    
    def download_symbol(
        self,
        symbol: str,
        timeframes: List[str] = None,
        years: int = DEFAULT_YEARS
    ) -> Dict[str, pd.DataFrame]:
        """
        下载单个币种的所有时间周期数据
        
        Args:
            symbol: 交易对
            timeframes: 时间周期列表
            years: 下载年数
            
        Returns:
            {timeframe: DataFrame} 字典
        """
        if timeframes is None:
            timeframes = DEFAULT_TIMEFRAMES
        
        results = {}
        since = int((datetime.now() - timedelta(days=365 * years)).timestamp() * 1000)
        
        for tf in timeframes:
            logger.info(f"开始下载: {symbol} {tf}")
            df = self.fetch_ohlcv(symbol, tf, since=since)
            
            if not df.empty:
                # 保存到文件
                filename = f"{symbol.replace('/', '_')}_{tf}.csv"
                filepath = self.output_dir / filename
                df.to_csv(filepath, index=False)
                logger.info(f"已保存: {filepath} ({len(df)} rows)")
                results[tf] = df
            else:
                logger.warning(f"无数据: {symbol} {tf}")
        
        return results
    
    def download_all(
        self,
        symbols: List[str] = None,
        timeframes: List[str] = None,
        years: int = DEFAULT_YEARS,
        max_workers: int = 2
    ):
        """
        并行下载所有币种数据
        
        Args:
            symbols: 交易对列表
            timeframes: 时间周期列表
            years: 下载年数
            max_workers: 并行下载数
        """
        if symbols is None:
            symbols = DEFAULT_SYMBOLS
        if timeframes is None:
            timeframes = DEFAULT_TIMEFRAMES
        
        logger.info(f"开始下载 {len(symbols)} 个币种, {len(timeframes)} 个时间周期, {years} 年数据")
        
        all_results = {}
        
        # 串行下载每个币种（交易所有速率限制）
        for symbol in symbols:
            try:
                results = self.download_symbol(symbol, timeframes, years)
                all_results[symbol] = results
            except Exception as e:
                logger.error(f"下载失败 {symbol}: {e}")
                continue
        
        # 生成下载报告
        self._generate_report(all_results)
        
        return all_results
    
    def _generate_report(self, results: Dict):
        """生成下载报告"""
        report_path = self.output_dir / 'download_report.txt'
        
        with open(report_path, 'w') as f:
            f.write(f"Kronos Pro 6.0 数据下载报告\n")
            f.write(f"生成时间: {datetime.now().isoformat()}\n")
            f.write("=" * 50 + "\n\n")
            
            total_rows = 0
            for symbol, timeframes in results.items():
                f.write(f"{symbol}:\n")
                for tf, df in timeframes.items():
                    rows = len(df) if not df.empty else 0
                    total_rows += rows
                    if rows > 0:
                        start = df['timestamps'].min()
                        end = df['timestamps'].max()
                        f.write(f"  {tf}: {rows} rows ({start} ~ {end})\n")
                    else:
                        f.write(f"  {tf}: 无数据\n")
                f.write("\n")
            
            f.write(f"\n总计: {total_rows} 条数据\n")
        
        logger.info(f"报告已保存: {report_path}")


class DataPreprocessor:
    """数据预处理管道"""
    
    def __init__(self, raw_dir: str = './data/raw', processed_dir: str = './data/processed'):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def process_file(self, filepath: Path) -> pd.DataFrame:
        """处理单个文件"""
        logger.info(f"处理: {filepath.name}")
        
        df = pd.read_csv(filepath)
        
        # 确保时间戳格式正确
        df['timestamps'] = pd.to_datetime(df['timestamps'])
        df = df.sort_values('timestamps').reset_index(drop=True)
        
        # 处理缺失值
        df = self._fill_missing(df)
        
        # 添加时间特征
        df = self._add_time_features(df)
        
        # 计算技术指标
        df = self._add_technical_indicators(df)
        
        # 归一化价格数据（保留原始数据用于反归一化）
        df = self._normalize(df)
        
        return df
    
    def _fill_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """填充缺失值"""
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount']
        
        for col in numeric_cols:
            if col in df.columns:
                # 前向填充
                df[col] = df[col].fillna(method='ffill')
                # 后向填充（处理开头的缺失值）
                df[col] = df[col].fillna(method='bfill')
        
        return df
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加时间特征"""
        df['minute'] = df['timestamps'].dt.minute
        df['hour'] = df['timestamps'].dt.hour
        df['weekday'] = df['timestamps'].dt.weekday
        df['day'] = df['timestamps'].dt.day
        df['month'] = df['timestamps'].dt.month
        
        # 周期性编码
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['weekday_sin'] = np.sin(2 * np.pi * df['weekday'] / 7)
        df['weekday_cos'] = np.cos(2 * np.pi * df['weekday'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        return df
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加技术指标"""
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        volume = df['volume'].values
        
        # 移动平均
        df['sma_7'] = pd.Series(close).rolling(7).mean().values
        df['sma_25'] = pd.Series(close).rolling(25).mean().values
        df['sma_99'] = pd.Series(close).rolling(99).mean().values
        
        # EMA
        df['ema_12'] = pd.Series(close).ewm(span=12, adjust=False).mean().values
        df['ema_26'] = pd.Series(close).ewm(span=26, adjust=False).mean().values
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = pd.Series(df['macd']).ewm(span=9, adjust=False).mean().values
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # RSI
        df['rsi_14'] = self._calculate_rsi(close, 14)
        
        # Bollinger Bands
        df['bb_mid'] = df['sma_25']
        df['bb_std'] = pd.Series(close).rolling(25).std().values
        df['bb_upper'] = df['bb_mid'] + 2 * df['bb_std']
        df['bb_lower'] = df['bb_mid'] - 2 * df['bb_std']
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid']
        
        # ATR (Average True Range)
        df['atr_14'] = self._calculate_atr(high, low, close, 14)
        
        # 成交量特征
        df['volume_sma_20'] = pd.Series(volume).rolling(20).mean().values
        df['volume_ratio'] = volume / (df['volume_sma_20'] + 1e-8)
        
        # 收益率
        df['returns'] = pd.Series(close).pct_change().values
        df['log_returns'] = np.log(close / np.roll(close, 1))
        df.loc[0, 'log_returns'] = 0
        
        # 波动率
        df['volatility_20'] = pd.Series(df['returns']).rolling(20).std().values
        
        # 填充NaN
        df = df.fillna(method='bfill').fillna(0)
        
        return df
    
    def _calculate_rsi(self, prices: np.ndarray, period: int = 14) -> np.ndarray:
        """计算RSI"""
        deltas = np.diff(prices)
        seed = deltas[:period + 1]
        up = seed[seed >= 0].sum() / period
        down = -seed[seed < 0].sum() / period
        rs = up / (down + 1e-8)
        rsi = np.zeros_like(prices)
        rsi[:period] = 100. - 100. / (1. + rs)
        
        for i in range(period, len(prices)):
            delta = deltas[i - 1]
            if delta > 0:
                upval = delta
                downval = 0.
            else:
                upval = 0.
                downval = -delta
            
            up = (up * (period - 1) + upval) / period
            down = (down * (period - 1) + downval) / period
            rs = up / (down + 1e-8)
            rsi[i] = 100. - 100. / (1. + rs)
        
        return rsi
    
    def _calculate_atr(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        period: int = 14
    ) -> np.ndarray:
        """计算ATR"""
        tr1 = high - low
        tr2 = np.abs(high - np.roll(close, 1))
        tr3 = np.abs(low - np.roll(close, 1))
        tr = np.maximum(tr1, np.maximum(tr2, tr3))
        tr[0] = tr1[0]
        
        atr = pd.Series(tr).rolling(period).mean().values
        return atr
    
    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """归一化"""
        # 保存原始价格用于反归一化
        df['close_raw'] = df['close'].copy()
        df['open_raw'] = df['open'].copy()
        df['high_raw'] = df['high'].copy()
        df['low_raw'] = df['low'].copy()
        
        # 计算滚动统计量用于归一化
        window = 168  # 7天
        for col in ['open', 'high', 'low', 'close']:
            rolling_mean = df[col].rolling(window, min_periods=1).mean()
            rolling_std = df[col].rolling(window, min_periods=1).std().fillna(1)
            df[f'{col}_norm'] = (df[col] - rolling_mean) / (rolling_std + 1e-8)
            df[f'{col}_norm'] = df[f'{col}_norm'].clip(-5, 5)
        
        return df
    
    def process_all(self):
        """处理所有原始数据文件"""
        csv_files = list(self.raw_dir.glob('*.csv'))
        
        if not csv_files:
            logger.warning(f"未找到CSV文件: {self.raw_dir}")
            return
        
        logger.info(f"找到 {len(csv_files)} 个文件待处理")
        
        for filepath in csv_files:
            try:
                df = self.process_file(filepath)
                
                # 保存处理后的数据
                output_path = self.processed_dir / filepath.name
                df.to_csv(output_path, index=False)
                logger.info(f"已保存: {output_path} ({len(df)} rows)")
                
            except Exception as e:
                logger.error(f"处理失败 {filepath.name}: {e}")
                continue
        
        logger.info("数据预处理完成!")


def main():
    parser = argparse.ArgumentParser(description='Kronos Pro 6.0 数据下载器')
    parser.add_argument('--symbols', nargs='+', default=DEFAULT_SYMBOLS, help='交易对列表')
    parser.add_argument('--timeframes', nargs='+', default=DEFAULT_TIMEFRAMES, help='时间周期列表')
    parser.add_argument('--years', type=int, default=DEFAULT_YEARS, help='下载年数')
    parser.add_argument('--output', type=str, default='./data/raw', help='输出目录')
    parser.add_argument('--exchange', type=str, default='binance', help='交易所')
    parser.add_argument('--preprocess', action='store_true', help='下载后执行预处理')
    
    args = parser.parse_args()
    
    # 下载数据
    downloader = CryptoDataDownloader(
        output_dir=args.output,
        exchange_id=args.exchange
    )
    
    results = downloader.download_all(
        symbols=args.symbols,
        timeframes=args.timeframes,
        years=args.years
    )
    
    # 可选：执行预处理
    if args.preprocess:
        preprocessor = DataPreprocessor(
            raw_dir=args.output,
            processed_dir='./data/processed'
        )
        preprocessor.process_all()
    
    logger.info("数据下载完成!")


if __name__ == '__main__':
    main()
