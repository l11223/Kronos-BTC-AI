"""
Kronos BTC 终极预测系统 - 恐惧贪婪指数
使用 Alternative.me 免费 API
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


class FearGreedIndex:
    """
    恐惧贪婪指数
    
    逆向思维:
    - 极度恐惧 (0-25) = 抄底机会
    - 极度贪婪 (75-100) = 出货机会
    
    数据来源: Alternative.me (免费，无需API Key)
    """
    
    API_URL = "https://api.alternative.me/fng/"
    
    def __init__(self, cache_ttl: int = 3600):
        """
        初始化
        
        Args:
            cache_ttl: 缓存有效期 (秒)，默认1小时
        """
        self.cache_ttl = cache_ttl
        self._cache = None
        self._cache_time = None
    
    def get_current(self) -> Dict:
        """
        获取当前恐惧贪婪指数
        
        Returns:
            结果字典
        """
        # 检查缓存
        if self._is_cache_valid():
            return self._cache
        
        if not HAS_REQUESTS:
            return self._mock_response()
        
        try:
            response = requests.get(f"{self.API_URL}?limit=1", timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get('data'):
                item = data['data'][0]
                value = int(item['value'])
                classification = item['value_classification']
                
                # 计算信号
                signal, score = self._calc_signal(value)
                
                result = {
                    'value': value,
                    'classification': classification,
                    'signal': signal,
                    'score': score,
                    'direction': 'long' if score > 0 else ('short' if score < 0 else 'neutral'),
                    'confidence': abs(score),
                    'timestamp': datetime.fromtimestamp(int(item['timestamp'])).isoformat(),
                    'source': 'alternative.me'
                }
                
                # 更新缓存
                self._cache = result
                self._cache_time = datetime.now()
                
                return result
            
        except Exception as e:
            logger.error(f"获取恐惧贪婪指数失败: {e}")
        
        return self._mock_response()
    
    def get_history(self, days: int = 30) -> list:
        """
        获取历史数据
        
        Args:
            days: 天数
            
        Returns:
            历史数据列表
        """
        if not HAS_REQUESTS:
            return []
        
        try:
            response = requests.get(f"{self.API_URL}?limit={days}", timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get('data'):
                history = []
                for item in data['data']:
                    value = int(item['value'])
                    signal, score = self._calc_signal(value)
                    history.append({
                        'value': value,
                        'classification': item['value_classification'],
                        'signal': signal,
                        'score': score,
                        'timestamp': datetime.fromtimestamp(int(item['timestamp'])).isoformat()
                    })
                return history
            
        except Exception as e:
            logger.error(f"获取历史数据失败: {e}")
        
        return []
    
    def _calc_signal(self, value: int) -> tuple:
        """
        计算信号和得分
        
        逆向思维:
        - 极度恐惧 -> 买入信号
        - 极度贪婪 -> 卖出信号
        
        Returns:
            (signal, score)
        """
        if value < 20:
            return 'strong_buy', 0.8
        elif value < 35:
            return 'buy', 0.5
        elif value < 45:
            return 'weak_buy', 0.2
        elif value <= 55:
            return 'neutral', 0.0
        elif value < 65:
            return 'weak_sell', -0.2
        elif value < 80:
            return 'sell', -0.5
        else:
            return 'strong_sell', -0.8
    
    def _is_cache_valid(self) -> bool:
        """检查缓存是否有效"""
        if self._cache is None or self._cache_time is None:
            return False
        
        elapsed = (datetime.now() - self._cache_time).total_seconds()
        return elapsed < self.cache_ttl
    
    def _mock_response(self) -> Dict:
        """模拟响应"""
        import random
        random.seed(int(datetime.now().timestamp()) // 3600)  # 每小时变化
        
        value = random.randint(30, 70)
        signal, score = self._calc_signal(value)
        
        return {
            'value': value,
            'classification': self._get_classification(value),
            'signal': signal,
            'score': score,
            'direction': 'long' if score > 0 else ('short' if score < 0 else 'neutral'),
            'confidence': abs(score),
            'timestamp': datetime.now().isoformat(),
            'source': 'mock'
        }
    
    def _get_classification(self, value: int) -> str:
        """获取分类"""
        if value < 25:
            return 'Extreme Fear'
        elif value < 45:
            return 'Fear'
        elif value <= 55:
            return 'Neutral'
        elif value < 75:
            return 'Greed'
        else:
            return 'Extreme Greed'
    
    # ============================================
    # 兼容接口 (修复缺失方法)
    # ============================================
    
    def get_signal(self) -> Dict:
        """
        获取交易信号 (兼容接口)
        
        这是 get_current 的别名
        """
        return self.get_current()
    
    def analyze(self) -> Dict:
        """
        分析当前情绪 (扩展接口)
        """
        current = self.get_current()
        history = self.get_history(7)  # 7天历史
        
        # 计算趋势
        if len(history) >= 2:
            recent_avg = sum(h['value'] for h in history[:3]) / 3
            older_avg = sum(h['value'] for h in history[3:]) / max(1, len(history) - 3)
            trend = 'improving' if recent_avg < older_avg else 'worsening'
        else:
            trend = 'unknown'
        
        return {
            **current,
            'trend': trend,
            'history_days': len(history)
        }
