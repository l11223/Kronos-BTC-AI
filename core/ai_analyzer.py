"""
Kronos BTC 终极预测系统 - AI 大模型分析器
集成 Groq/GLM4/DeepSeek 进行市场深度分析
"""

import logging
import json
from typing import Dict, Optional, List
from datetime import datetime
from abc import ABC, abstractmethod

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# 导入配置
try:
    from config.api_config import get_config
    HAS_CONFIG = True
except ImportError:
    HAS_CONFIG = False

# 尝试导入 HTTP 客户端
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


# ============================================
# AI 分析器基类
# ============================================

class BaseAIAnalyzer(ABC):
    """AI 分析器基类"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key
        self._available = False
    
    @abstractmethod
    def analyze_market(self, data: Dict) -> Dict:
        """分析市场数据"""
        pass
    
    @property
    def is_available(self) -> bool:
        return self._available and bool(self.api_key)


# ============================================
# Groq 分析器 (Llama 3.3 70B)
# ============================================

class GroqAnalyzer(BaseAIAnalyzer):
    """
    Groq 分析器
    
    使用 Llama 3.3 70B 进行快速市场分析
    特点：速度极快，适合实时分析
    """
    
    API_URL = "https://api.groq.com/openai/v1/chat/completions"
    
    def __init__(self, api_key: str = None, model: str = "llama-3.3-70b-versatile"):
        super().__init__(api_key)
        self.model = model
        
        if HAS_CONFIG and not api_key:
            config = get_config()
            self.api_key = config.ai.groq_api_key
            self.model = config.ai.groq_model
        
        self._available = HAS_REQUESTS and bool(self.api_key)
    
    def analyze_market(self, data: Dict) -> Dict:
        """
        分析市场数据
        
        Args:
            data: 包含价格、指标、情绪等的数据字典
            
        Returns:
            分析结果
        """
        if not self.is_available:
            return self._mock_analysis(data)
        
        try:
            prompt = self._build_prompt(data)
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": """你是一位专业的加密货币分析师，专注于BTC技术分析和市场预测。
请根据提供的数据给出简洁明确的分析和建议。
回复格式：JSON格式，包含 direction(long/short/neutral), confidence(0-1), reasoning(简短理由), key_levels(关键价位)"""
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": 0.3,
                "max_tokens": 500
            }
            
            response = requests.post(self.API_URL, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            
            result = response.json()
            content = result['choices'][0]['message']['content']
            
            # 尝试解析 JSON
            try:
                analysis = json.loads(content)
            except json.JSONDecodeError:
                analysis = {
                    'direction': 'neutral',
                    'confidence': 0.5,
                    'reasoning': content[:200],
                    'raw': content
                }
            
            analysis['model'] = 'groq-llama3.3'
            analysis['timestamp'] = datetime.now().isoformat()
            
            return analysis
            
        except Exception as e:
            logger.error(f"Groq 分析失败: {e}")
            return self._mock_analysis(data)
    
    def _build_prompt(self, data: Dict) -> str:
        """构建分析提示"""
        return f"""请分析以下BTC市场数据：

当前价格: ${data.get('price', 'N/A'):,.2f}
24h涨跌: {data.get('change_24h', 'N/A')}%

技术指标:
- RSI(14): {data.get('rsi', 'N/A')}
- MACD: {data.get('macd', 'N/A')}
- 布林带位置: {data.get('bb_position', 'N/A')}

情绪指标:
- 恐惧贪婪指数: {data.get('fear_greed', 'N/A')}
- 市场情绪: {data.get('sentiment', 'N/A')}

链上数据:
- 交易所净流入: {data.get('exchange_netflow', 'N/A')} BTC

多周期趋势:
- 1H: {data.get('trend_1h', 'N/A')}
- 4H: {data.get('trend_4h', 'N/A')}
- 1D: {data.get('trend_1d', 'N/A')}

请给出你的分析和交易建议（JSON格式）。"""
    
    def _mock_analysis(self, data: Dict) -> Dict:
        """模拟分析"""
        # 基于简单规则的模拟
        rsi = data.get('rsi', 50)
        
        if rsi < 30:
            direction = 'long'
            confidence = 0.6
            reasoning = 'RSI超卖，可能反弹'
        elif rsi > 70:
            direction = 'short'
            confidence = 0.6
            reasoning = 'RSI超买，可能回调'
        else:
            direction = 'neutral'
            confidence = 0.4
            reasoning = '指标中性，建议观望'
        
        return {
            'direction': direction,
            'confidence': confidence,
            'reasoning': reasoning,
            'model': 'groq-mock',
            'timestamp': datetime.now().isoformat()
        }


# ============================================
# DeepSeek 分析器
# ============================================

class DeepSeekAnalyzer(BaseAIAnalyzer):
    """
    DeepSeek 分析器
    
    使用 DeepSeek 进行深度市场分析
    特点：推理能力强，适合复杂分析
    """
    
    API_URL = "https://api.deepseek.com/v1/chat/completions"
    
    def __init__(self, api_key: str = None):
        super().__init__(api_key)
        
        if HAS_CONFIG and not api_key:
            config = get_config()
            self.api_key = config.ai.deepseek_api_key
        
        self._available = HAS_REQUESTS and bool(self.api_key)
    
    def analyze_market(self, data: Dict) -> Dict:
        """分析市场数据"""
        if not self.is_available:
            return self._mock_analysis(data)
        
        try:
            prompt = self._build_deep_analysis_prompt(data)
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": "deepseek-chat",
                "messages": [
                    {
                        "role": "system",
                        "content": "你是顶级量化交易专家，请进行深度市场分析，回复JSON格式。"
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                "temperature": 0.2,
                "max_tokens": 800
            }
            
            response = requests.post(self.API_URL, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            content = result['choices'][0]['message']['content']
            
            try:
                analysis = json.loads(content)
            except json.JSONDecodeError:
                analysis = {
                    'direction': 'neutral',
                    'confidence': 0.5,
                    'reasoning': content[:300],
                    'raw': content
                }
            
            analysis['model'] = 'deepseek'
            analysis['timestamp'] = datetime.now().isoformat()
            
            return analysis
            
        except Exception as e:
            logger.error(f"DeepSeek 分析失败: {e}")
            return self._mock_analysis(data)
    
    def _build_deep_analysis_prompt(self, data: Dict) -> str:
        """构建深度分析提示"""
        return f"""作为量化交易专家，请对BTC进行深度分析：

【市场数据】
价格: ${data.get('price', 0):,.2f}
24h变化: {data.get('change_24h', 0)}%
成交量比: {data.get('volume_ratio', 1)}x

【技术面】
RSI: {data.get('rsi', 50)} | MACD: {data.get('macd', 0)} | ATR: {data.get('atr', 0)}

【情绪面】
恐惧贪婪: {data.get('fear_greed', 50)} | 链上净流入: {data.get('exchange_netflow', 0)} BTC

【多周期】
1H: {data.get('trend_1h', 'N/A')} | 4H: {data.get('trend_4h', 'N/A')} | 1D: {data.get('trend_1d', 'N/A')}

请输出JSON:
{{
    "direction": "long/short/neutral",
    "confidence": 0.0-1.0,
    "entry_zone": [min, max],
    "stop_loss": price,
    "take_profit": [tp1, tp2],
    "risk_reward": ratio,
    "reasoning": "详细分析",
    "key_risks": ["风险1", "风险2"]
}}"""
    
    def _mock_analysis(self, data: Dict) -> Dict:
        """模拟分析"""
        price = data.get('price', 50000)
        return {
            'direction': 'neutral',
            'confidence': 0.5,
            'entry_zone': [price * 0.99, price * 1.01],
            'stop_loss': price * 0.95,
            'take_profit': [price * 1.05, price * 1.10],
            'reasoning': 'DeepSeek API 不可用，使用模拟分析',
            'model': 'deepseek-mock',
            'timestamp': datetime.now().isoformat()
        }


# ============================================
# GLM4 分析器 (智谱)
# ============================================

class GLM4Analyzer(BaseAIAnalyzer):
    """
    GLM4 分析器 (智谱AI)
    
    特点：中文理解能力强
    """
    
    API_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    
    def __init__(self, api_key: str = None):
        super().__init__(api_key)
        
        if HAS_CONFIG and not api_key:
            config = get_config()
            self.api_key = config.ai.glm4_api_key
        
        self._available = HAS_REQUESTS and bool(self.api_key)
    
    def analyze_market(self, data: Dict) -> Dict:
        """分析市场"""
        if not self.is_available:
            return self._mock_analysis(data)
        
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": "glm-4",
                "messages": [
                    {
                        "role": "user",
                        "content": f"""分析BTC市场：
价格: ${data.get('price', 0):,.2f}
RSI: {data.get('rsi', 50)}
恐惧贪婪: {data.get('fear_greed', 50)}

请用JSON回复：direction, confidence, reasoning"""
                    }
                ],
                "temperature": 0.3
            }
            
            response = requests.post(self.API_URL, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            
            result = response.json()
            content = result['choices'][0]['message']['content']
            
            try:
                analysis = json.loads(content)
            except:
                analysis = {'direction': 'neutral', 'confidence': 0.5, 'reasoning': content[:200]}
            
            analysis['model'] = 'glm4'
            analysis['timestamp'] = datetime.now().isoformat()
            
            return analysis
            
        except Exception as e:
            logger.error(f"GLM4 分析失败: {e}")
            return self._mock_analysis(data)
    
    def _mock_analysis(self, data: Dict) -> Dict:
        return {
            'direction': 'neutral',
            'confidence': 0.5,
            'reasoning': 'GLM4 API 不可用',
            'model': 'glm4-mock',
            'timestamp': datetime.now().isoformat()
        }


# ============================================
# AI 分析管理器
# ============================================

class AIAnalysisManager:
    """
    AI 分析管理器
    
    功能:
    - 多模型融合分析
    - 自动选择最佳模型
    - 结果聚合
    """
    
    def __init__(self):
        self.analyzers = {
            'groq': GroqAnalyzer(),
            'deepseek': DeepSeekAnalyzer(),
            'glm4': GLM4Analyzer()
        }
    
    def analyze(self, data: Dict, models: List[str] = None) -> Dict:
        """
        运行 AI 分析
        
        Args:
            data: 市场数据
            models: 要使用的模型列表 (默认使用所有可用模型)
            
        Returns:
            聚合分析结果
        """
        if models is None:
            models = [name for name, analyzer in self.analyzers.items() if analyzer.is_available]
        
        if not models:
            # 没有可用模型，使用模拟
            models = ['groq']
        
        results = {}
        directions = []
        confidences = []
        
        for model_name in models:
            analyzer = self.analyzers.get(model_name)
            if analyzer:
                result = analyzer.analyze_market(data)
                results[model_name] = result
                
                if result.get('direction') in ['long', 'short', 'neutral']:
                    directions.append(result['direction'])
                    confidences.append(result.get('confidence', 0.5))
        
        # 投票聚合
        if directions:
            long_count = sum(1 for d in directions if d == 'long')
            short_count = sum(1 for d in directions if d == 'short')
            
            if long_count > short_count:
                final_direction = 'long'
            elif short_count > long_count:
                final_direction = 'short'
            else:
                final_direction = 'neutral'
            
            avg_confidence = np.mean(confidences)
        else:
            final_direction = 'neutral'
            avg_confidence = 0.5
        
        return {
            'direction': final_direction,
            'confidence': avg_confidence,
            'models_used': len(results),
            'individual_results': results,
            'timestamp': datetime.now().isoformat()
        }
    
    def get_available_models(self) -> List[str]:
        """获取可用模型列表"""
        return [name for name, analyzer in self.analyzers.items() if analyzer.is_available]
    
    def print_status(self):
        """打印模型状态"""
        print("\n=== AI 模型状态 ===")
        for name, analyzer in self.analyzers.items():
            icon = "✓" if analyzer.is_available else "✗"
            print(f"  {icon} {name.upper()}: {'可用' if analyzer.is_available else '不可用'}")
        print()
