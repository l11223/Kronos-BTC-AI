"""
Kronos BTC 终极预测系统 - 交易所流入流出
链上数据分析
"""

import logging
from typing import Dict, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


class ExchangeFlowTracker:
    """
    交易所流入流出追踪
    
    逻辑:
    - 净流入 (正值) = 用户存入交易所准备卖出 = 卖压 = 看跌
    - 净流出 (负值) = 用户提币囤积 = 买压 = 看涨
    
    数据来源: CryptoQuant (需要 API Key) 或模拟数据
    """
    
    def __init__(self, api_key: Optional[str] = None, cache_ttl: int = 3600):
        """
        初始化
        
        Args:
            api_key: CryptoQuant API Key (可选)
            cache_ttl: 缓存有效期
        """
        self.api_key = api_key
        self.cache_ttl = cache_ttl
        self._cache = None
        self._cache_time = None
    
    def get_netflow(self) -> Dict:
        """
        获取交易所净流入流出
        
        Returns:
            结果字典
        """
        # 检查缓存
        if self._is_cache_valid():
            return self._cache
        
        # 如果有 API Key，尝试获取真实数据
        if self.api_key and HAS_REQUESTS:
            result = self._fetch_real_data()
            if result:
                self._cache = result
                self._cache_time = datetime.now()
                return result
        
        # 使用模拟数据
        return self._mock_response()
    
    def _fetch_real_data(self) -> Optional[Dict]:
        """获取 CryptoQuant 真实数据"""
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"}
            url = "https://api.cryptoquant.com/v1/btc/exchange-flows/netflow"
            params = {"window": "day", "limit": 1}
            
            response = requests.get(url, headers=headers, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get('result') and data['result'].get('data'):
                item = data['result']['data'][0]
                netflow = float(item.get('netflow', 0))
                
                signal, score = self._calc_signal(netflow)
                
                return {
                    'netflow_btc': netflow,
                    'signal': signal,
                    'score': score,
                    'direction': 'long' if score > 0 else ('short' if score < 0 else 'neutral'),
                    'confidence': abs(score),
                    'timestamp': item.get('datetime', datetime.now().isoformat()),
                    'source': 'cryptoquant'
                }
        except Exception as e:
            logger.warning(f"获取 CryptoQuant 数据失败: {e}")
        
        return None
    
    def _calc_signal(self, netflow: float) -> tuple:
        """
        计算信号
        
        Args:
            netflow: 净流入量 (BTC)
            
        Returns:
            (signal, score)
        """
        # 典型的日净流入在 -5000 到 +5000 BTC 之间
        if netflow < -3000:
            return 'strong_bullish', 0.7
        elif netflow < -1000:
            return 'bullish', 0.4
        elif netflow < -200:
            return 'weak_bullish', 0.2
        elif netflow <= 200:
            return 'neutral', 0.0
        elif netflow < 1000:
            return 'weak_bearish', -0.2
        elif netflow < 3000:
            return 'bearish', -0.4
        else:
            return 'strong_bearish', -0.7
    
    def _is_cache_valid(self) -> bool:
        """检查缓存有效性"""
        if self._cache is None or self._cache_time is None:
            return False
        
        elapsed = (datetime.now() - self._cache_time).total_seconds()
        return elapsed < self.cache_ttl
    
    def _mock_response(self) -> Dict:
        """模拟响应"""
        import random
        random.seed(int(datetime.now().timestamp()) // 3600 + 100)
        
        # 模拟净流入 (-3000 到 +3000 BTC)
        netflow = random.uniform(-3000, 3000)
        signal, score = self._calc_signal(netflow)
        
        return {
            'netflow_btc': netflow,
            'signal': signal,
            'score': score,
            'direction': 'long' if score > 0 else ('short' if score < 0 else 'neutral'),
            'confidence': abs(score),
            'timestamp': datetime.now().isoformat(),
            'source': 'mock'
        }
    
    def get_reserve(self) -> Dict:
        """
        获取交易所 BTC 储备
        
        储备减少 = 长期看涨
        """
        import random
        random.seed(int(datetime.now().timestamp()) // 86400)
        
        # 模拟储备 (约 200-250 万 BTC)
        reserve = random.uniform(2000000, 2500000)
        
        return {
            'reserve_btc': reserve,
            'timestamp': datetime.now().isoformat(),
            'source': 'mock'
        }
