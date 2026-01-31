"""
Kronos 10.0 - 统一数据管理器
解决接口不一致问题，提供标准化的数据访问接口
"""

import logging
import time
from typing import Dict, List, Optional, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import threading
from queue import Queue

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PriceData:
    """价格数据结构"""
    symbol: str
    price: float
    timestamp: datetime
    volume_24h: float = 0
    change_24h: float = 0
    high_24h: float = 0
    low_24h: float = 0


@dataclass
class OHLCVData:
    """K线数据结构"""
    df: pd.DataFrame
    timeframe: str
    symbol: str
    exchange: str
    last_update: datetime


class DataSource(Enum):
    """数据来源"""
    EXCHANGE = "exchange"
    CACHE = "cache"
    SAMPLE = "sample"


class UnifiedDataManager:
    """
    统一数据管理器 v10.0
    
    功能:
    - 标准化接口 (解决接口不一致问题)
    - 多层缓存 (内存 + 文件)
    - 智能降级 (交易所 → 缓存 → 样本数据)
    - 实时订阅
    
    借鉴: Hummingbot 的 MarketDataProvider
    """
    
    SYMBOL = 'BTC/USDT'
    
    def __init__(self, cache_ttl: int = 60):
        """
        初始化
        
        Args:
            cache_ttl: 缓存有效期 (秒)
        """
        self.cache_ttl = cache_ttl
        
        # 内存缓存
        self._price_cache: Optional[PriceData] = None
        self._ohlcv_cache: Dict[str, OHLCVData] = {}
        
        # 底层数据管理器
        self._btc_manager = None
        self._exchange_manager = None
        
        # 实时数据
        self._ws_running = False
        self._price_callbacks: List[Callable] = []
        
        self._init_managers()
    
    def _init_managers(self):
        """初始化底层管理器"""
        try:
            from data.btc_downloader import BTCDataManager, ExchangeManager
            self._btc_manager = BTCDataManager()
            self._exchange_manager = self._btc_manager.exchange_manager
            logger.info("数据管理器初始化成功")
        except Exception as e:
            logger.warning(f"数据管理器初始化失败: {e}")
    
    # ============================================
    # 标准化接口
    # ============================================
    
    def get_realtime_price(self) -> PriceData:
        """
        获取实时价格 (标准接口)
        
        Returns:
            PriceData 对象
        """
        # 检查缓存
        if self._price_cache and self._is_price_fresh():
            return self._price_cache
        
        # 尝试从交易所获取
        price_data = self._fetch_price_from_exchange()
        
        if price_data:
            self._price_cache = price_data
            return price_data
        
        # 降级到样本数据
        return self._generate_sample_price()
    
    def get_ohlcv(
        self,
        timeframe: str = '1h',
        limit: int = 100,
        force_refresh: bool = False
    ) -> pd.DataFrame:
        """
        获取K线数据 (标准接口)
        
        Args:
            timeframe: 时间周期 ('1m', '5m', '15m', '1h', '4h', '1d')
            limit: 数据条数
            force_refresh: 强制刷新
            
        Returns:
            DataFrame with columns: [timestamp, open, high, low, close, volume]
        """
        cache_key = f"{timeframe}_{limit}"
        
        # 检查缓存
        if not force_refresh and cache_key in self._ohlcv_cache:
            cached = self._ohlcv_cache[cache_key]
            if self._is_ohlcv_fresh(cached):
                return cached.df.copy()
        
        # 尝试从交易所获取
        df = self._fetch_ohlcv_from_exchange(timeframe, limit)
        
        if df is not None and not df.empty:
            self._ohlcv_cache[cache_key] = OHLCVData(
                df=df,
                timeframe=timeframe,
                symbol=self.SYMBOL,
                exchange=self._get_current_exchange(),
                last_update=datetime.now()
            )
            return df.copy()
        
        # 降级到样本数据
        return self._generate_sample_ohlcv(timeframe, limit)
    
    def get_btc_data(
        self,
        timeframe: str = '1h',
        limit: int = 100
    ) -> pd.DataFrame:
        """
        获取BTC数据 (兼容旧接口)
        
        这是 get_ohlcv 的别名，用于兼容旧代码
        """
        return self.get_ohlcv(timeframe=timeframe, limit=limit)
    
    def get_multi_timeframe(
        self,
        timeframes: List[str] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        获取多周期数据
        
        Args:
            timeframes: 周期列表，默认 ['1h', '4h', '1d']
            
        Returns:
            {timeframe: DataFrame} 字典
        """
        if timeframes is None:
            timeframes = ['1h', '4h', '1d']
        
        return {tf: self.get_ohlcv(tf) for tf in timeframes}
    
    def download_history(
        self,
        years: int = 3,
        timeframes: List[str] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        下载历史数据 (兼容旧接口)
        """
        if self._btc_manager:
            return self._btc_manager.download_history(years, timeframes)
        
        # 降级
        if timeframes is None:
            timeframes = ['1h', '4h', '1d']
        
        return {tf: self._generate_sample_ohlcv(tf, 1000) for tf in timeframes}
    
    # ============================================
    # 实时订阅
    # ============================================
    
    def subscribe_price(self, callback: Callable[[PriceData], None]):
        """
        订阅价格更新
        
        Args:
            callback: 回调函数，接收 PriceData
        """
        self._price_callbacks.append(callback)
        
        if not self._ws_running:
            self._start_price_polling()
    
    def unsubscribe_price(self, callback: Callable):
        """取消订阅"""
        if callback in self._price_callbacks:
            self._price_callbacks.remove(callback)
    
    def _start_price_polling(self):
        """启动价格轮询 (简化版，生产环境应使用 WebSocket)"""
        def poll():
            while self._price_callbacks:
                try:
                    price_data = self.get_realtime_price()
                    for callback in self._price_callbacks:
                        callback(price_data)
                except Exception as e:
                    logger.error(f"价格轮询错误: {e}")
                time.sleep(5)
            self._ws_running = False
        
        self._ws_running = True
        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
    
    # ============================================
    # 内部方法
    # ============================================
    
    def _fetch_price_from_exchange(self) -> Optional[PriceData]:
        """从交易所获取价格"""
        if not self._exchange_manager:
            return None
        
        try:
            exchange = self._exchange_manager.get_exchange()
            if exchange:
                ticker = exchange.fetch_ticker(self.SYMBOL)
                return PriceData(
                    symbol=self.SYMBOL,
                    price=ticker['last'],
                    timestamp=datetime.now(),
                    volume_24h=ticker.get('quoteVolume', 0),
                    change_24h=ticker.get('percentage', 0),
                    high_24h=ticker.get('high', 0),
                    low_24h=ticker.get('low', 0)
                )
        except Exception as e:
            logger.warning(f"获取价格失败: {e}")
        
        return None
    
    def _fetch_ohlcv_from_exchange(
        self,
        timeframe: str,
        limit: int
    ) -> Optional[pd.DataFrame]:
        """从交易所获取K线"""
        if not self._exchange_manager:
            return None
        
        try:
            exchange = self._exchange_manager.get_exchange()
            if exchange:
                ohlcv = exchange.fetch_ohlcv(self.SYMBOL, timeframe, limit=limit)
                
                df = pd.DataFrame(
                    ohlcv,
                    columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
                )
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                
                return df
        except Exception as e:
            logger.warning(f"获取K线失败: {e}")
        
        return None
    
    def _generate_sample_price(self) -> PriceData:
        """生成样本价格"""
        base_price = 98000
        noise = np.random.normal(0, 500)
        
        return PriceData(
            symbol=self.SYMBOL,
            price=base_price + noise,
            timestamp=datetime.now(),
            volume_24h=1e9,
            change_24h=np.random.uniform(-3, 3),
            high_24h=base_price + 1000,
            low_24h=base_price - 1000
        )
    
    def _generate_sample_ohlcv(self, timeframe: str, limit: int) -> pd.DataFrame:
        """生成样本K线数据"""
        # 时间间隔映射
        interval_map = {
            '1m': 60, '5m': 300, '15m': 900,
            '1h': 3600, '4h': 14400, '1d': 86400
        }
        interval = interval_map.get(timeframe, 3600)
        
        # 生成时间戳
        end_time = datetime.now()
        timestamps = [end_time - timedelta(seconds=interval * i) for i in range(limit)]
        timestamps.reverse()
        
        # 生成价格 (随机游走)
        base_price = 98000
        returns = np.random.normal(0, 0.002, limit)  # 0.2% 波动
        prices = base_price * np.cumprod(1 + returns)
        
        # 生成 OHLCV
        data = []
        for i, (ts, close) in enumerate(zip(timestamps, prices)):
            volatility = close * 0.005  # 0.5% 日内波动
            high = close + np.random.uniform(0, volatility)
            low = close - np.random.uniform(0, volatility)
            open_price = prices[i-1] if i > 0 else close
            volume = np.random.uniform(1000, 5000)
            
            data.append({
                'timestamp': ts,
                'open': open_price,
                'high': max(high, open_price, close),
                'low': min(low, open_price, close),
                'close': close,
                'volume': volume
            })
        
        return pd.DataFrame(data)
    
    def _is_price_fresh(self) -> bool:
        """检查价格缓存是否新鲜"""
        if not self._price_cache:
            return False
        elapsed = (datetime.now() - self._price_cache.timestamp).total_seconds()
        return elapsed < 10  # 10秒内有效
    
    def _is_ohlcv_fresh(self, cached: OHLCVData) -> bool:
        """检查K线缓存是否新鲜"""
        elapsed = (datetime.now() - cached.last_update).total_seconds()
        return elapsed < self.cache_ttl
    
    def _get_current_exchange(self) -> str:
        """获取当前交易所"""
        if self._exchange_manager:
            return self._exchange_manager.current_exchange or 'unknown'
        return 'sample'
    
    # ============================================
    # 状态查询
    # ============================================
    
    def get_status(self) -> Dict:
        """获取数据管理器状态"""
        return {
            'exchange': self._get_current_exchange(),
            'price_cached': self._price_cache is not None,
            'ohlcv_cached': len(self._ohlcv_cache),
            'ws_running': self._ws_running,
            'callbacks': len(self._price_callbacks)
        }


# 全局实例
_data_manager: Optional[UnifiedDataManager] = None


def get_data_manager() -> UnifiedDataManager:
    """获取全局数据管理器"""
    global _data_manager
    if _data_manager is None:
        _data_manager = UnifiedDataManager()
    return _data_manager
