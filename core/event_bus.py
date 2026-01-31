"""
Kronos 10.0 - 事件总线
借鉴 NautilusTrader 的事件驱动架构
"""

import logging
import asyncio
from typing import Dict, List, Callable, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from queue import Queue
import threading
import uuid

logger = logging.getLogger(__name__)


class EventType(Enum):
    """事件类型"""
    # 数据事件
    PRICE_UPDATE = "price_update"
    OHLCV_UPDATE = "ohlcv_update"
    ORDERBOOK_UPDATE = "orderbook_update"
    
    # 信号事件
    SIGNAL_GENERATED = "signal_generated"
    PREDICTION_READY = "prediction_ready"
    
    # 交易事件
    ORDER_SUBMITTED = "order_submitted"
    ORDER_FILLED = "order_filled"
    ORDER_CANCELLED = "order_cancelled"
    POSITION_OPENED = "position_opened"
    POSITION_CLOSED = "position_closed"
    
    # 风控事件
    RISK_ALERT = "risk_alert"
    DRAWDOWN_WARNING = "drawdown_warning"
    CIRCUIT_BREAKER = "circuit_breaker"
    
    # 系统事件
    SYSTEM_START = "system_start"
    SYSTEM_STOP = "system_stop"
    ERROR = "error"
    HEARTBEAT = "heartbeat"


@dataclass
class Event:
    """事件基类"""
    type: EventType
    data: Dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = "system"
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    
    def __str__(self):
        return f"Event({self.type.value}, source={self.source}, id={self.id})"


@dataclass
class PriceEvent(Event):
    """价格更新事件"""
    def __init__(self, price: float, symbol: str = "BTC/USDT", **kwargs):
        super().__init__(
            type=EventType.PRICE_UPDATE,
            data={'price': price, 'symbol': symbol, **kwargs}
        )


@dataclass
class SignalEvent(Event):
    """信号事件"""
    def __init__(self, direction: str, confidence: float, **kwargs):
        super().__init__(
            type=EventType.SIGNAL_GENERATED,
            data={'direction': direction, 'confidence': confidence, **kwargs}
        )


@dataclass
class RiskEvent(Event):
    """风险事件"""
    def __init__(self, level: str, message: str, **kwargs):
        super().__init__(
            type=EventType.RISK_ALERT,
            data={'level': level, 'message': message, **kwargs}
        )


class EventBus:
    """
    事件总线 v10.0
    
    功能:
    - 发布/订阅模式
    - 异步事件处理
    - 事件过滤
    - 事件历史
    
    借鉴: NautilusTrader MessageBus
    """
    
    def __init__(self, max_history: int = 1000):
        """
        初始化
        
        Args:
            max_history: 最大历史事件数
        """
        self._subscribers: Dict[EventType, List[Callable]] = {}
        self._all_subscribers: List[Callable] = []  # 订阅所有事件
        
        self._history: List[Event] = []
        self._max_history = max_history
        
        self._running = False
        self._event_queue: Queue = Queue()
        self._async_queue: asyncio.Queue = None
        
        self._lock = threading.Lock()
        self._stats = {
            'events_published': 0,
            'events_delivered': 0,
            'errors': 0
        }
    
    # ============================================
    # 订阅管理
    # ============================================
    
    def subscribe(
        self,
        event_type: EventType,
        callback: Callable[[Event], None]
    ):
        """
        订阅特定类型事件
        
        Args:
            event_type: 事件类型
            callback: 回调函数
        """
        with self._lock:
            if event_type not in self._subscribers:
                self._subscribers[event_type] = []
            
            if callback not in self._subscribers[event_type]:
                self._subscribers[event_type].append(callback)
                logger.debug(f"订阅 {event_type.value}: {callback.__name__}")
    
    def subscribe_all(self, callback: Callable[[Event], None]):
        """订阅所有事件"""
        with self._lock:
            if callback not in self._all_subscribers:
                self._all_subscribers.append(callback)
    
    def unsubscribe(
        self,
        event_type: EventType,
        callback: Callable
    ):
        """取消订阅"""
        with self._lock:
            if event_type in self._subscribers:
                if callback in self._subscribers[event_type]:
                    self._subscribers[event_type].remove(callback)
    
    def unsubscribe_all(self, callback: Callable):
        """取消订阅所有"""
        with self._lock:
            if callback in self._all_subscribers:
                self._all_subscribers.remove(callback)
    
    # ============================================
    # 事件发布
    # ============================================
    
    def publish(self, event: Event):
        """
        发布事件 (同步)
        
        Args:
            event: 事件对象
        """
        self._stats['events_published'] += 1
        
        # 记录历史
        self._add_to_history(event)
        
        # 获取订阅者
        subscribers = []
        with self._lock:
            if event.type in self._subscribers:
                subscribers.extend(self._subscribers[event.type])
            subscribers.extend(self._all_subscribers)
        
        # 通知订阅者
        for callback in subscribers:
            try:
                callback(event)
                self._stats['events_delivered'] += 1
            except Exception as e:
                self._stats['errors'] += 1
                logger.error(f"事件处理错误 ({callback.__name__}): {e}")
    
    def publish_async(self, event: Event):
        """
        异步发布事件 (非阻塞)
        
        Args:
            event: 事件对象
        """
        self._event_queue.put(event)
    
    async def publish_await(self, event: Event):
        """
        协程发布事件
        
        Args:
            event: 事件对象
        """
        if self._async_queue is None:
            self._async_queue = asyncio.Queue()
        
        await self._async_queue.put(event)
    
    # ============================================
    # 快捷发布方法
    # ============================================
    
    def emit_price(self, price: float, **kwargs):
        """发布价格更新"""
        self.publish(PriceEvent(price, **kwargs))
    
    def emit_signal(self, direction: str, confidence: float, **kwargs):
        """发布信号"""
        self.publish(SignalEvent(direction, confidence, **kwargs))
    
    def emit_risk(self, level: str, message: str, **kwargs):
        """发布风险警告"""
        self.publish(RiskEvent(level, message, **kwargs))
    
    def emit_error(self, error: str, source: str = "system"):
        """发布错误事件"""
        self.publish(Event(
            type=EventType.ERROR,
            data={'error': error},
            source=source
        ))
    
    # ============================================
    # 事件处理循环
    # ============================================
    
    def start(self):
        """启动事件处理循环"""
        if self._running:
            return
        
        self._running = True
        
        # 启动同步处理线程
        def process_loop():
            while self._running:
                try:
                    event = self._event_queue.get(timeout=0.1)
                    self.publish(event)
                except:
                    pass
        
        thread = threading.Thread(target=process_loop, daemon=True)
        thread.start()
        
        logger.info("事件总线已启动")
    
    def stop(self):
        """停止事件处理"""
        self._running = False
        logger.info("事件总线已停止")
    
    async def run_async(self):
        """运行异步事件循环"""
        if self._async_queue is None:
            self._async_queue = asyncio.Queue()
        
        self._running = True
        
        while self._running:
            try:
                event = await asyncio.wait_for(
                    self._async_queue.get(),
                    timeout=0.1
                )
                self.publish(event)
            except asyncio.TimeoutError:
                pass
            except Exception as e:
                logger.error(f"异步事件处理错误: {e}")
    
    # ============================================
    # 历史和状态
    # ============================================
    
    def _add_to_history(self, event: Event):
        """添加到历史"""
        self._history.append(event)
        
        # 限制历史大小
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]
    
    def get_history(
        self,
        event_type: EventType = None,
        limit: int = 100
    ) -> List[Event]:
        """
        获取历史事件
        
        Args:
            event_type: 过滤事件类型
            limit: 返回数量
        """
        if event_type:
            filtered = [e for e in self._history if e.type == event_type]
        else:
            filtered = self._history
        
        return filtered[-limit:]
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            **self._stats,
            'subscribers': sum(len(s) for s in self._subscribers.values()),
            'all_subscribers': len(self._all_subscribers),
            'history_size': len(self._history),
            'running': self._running
        }
    
    def clear_history(self):
        """清空历史"""
        self._history.clear()


# 全局事件总线
_event_bus: Optional[EventBus] = None


def get_event_bus() -> EventBus:
    """获取全局事件总线"""
    global _event_bus
    if _event_bus is None:
        _event_bus = EventBus()
    return _event_bus
