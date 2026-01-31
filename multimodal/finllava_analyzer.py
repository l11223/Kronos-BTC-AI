"""
Kronos Pro 6.0 - FinLLaVA 多模态金融分析器
支持 K线图分析、财经新闻解读、综合决策

FinLLaVA: 开源多模态金融大模型
"""

import os
import logging
from typing import Dict, List, Optional, Union
from pathlib import Path
from dataclasses import dataclass
import json

import numpy as np

logger = logging.getLogger(__name__)

# 尝试导入依赖
try:
    import torch
    from PIL import Image
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("PyTorch 未安装，部分功能不可用")

try:
    from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    logger.warning("Transformers 未安装，FinLLaVA 不可用")


@dataclass
class AnalysisResult:
    """分析结果"""
    signal: str  # 'bullish', 'bearish', 'neutral'
    confidence: float  # 0.0 - 1.0
    reasoning: str  # 分析理由
    key_points: List[str]  # 关键点
    raw_response: str  # 原始响应
    
    def to_dict(self) -> Dict:
        return {
            'signal': self.signal,
            'confidence': self.confidence,
            'reasoning': self.reasoning,
            'key_points': self.key_points,
            'raw_response': self.raw_response
        }


class FinLLaVAAnalyzer:
    """
    FinLLaVA 多模态金融分析器
    
    功能:
    - K线图技术分析
    - 财经新闻解读
    - 综合多源信息决策
    
    使用方法:
        analyzer = FinLLaVAAnalyzer()
        result = analyzer.analyze_chart("chart.png")
        result = analyzer.analyze_news("Bitcoin breaks $100,000...")
    """
    
    MODEL_ID = "TheFinAI/FinLLaVA"
    
    def __init__(
        self,
        model_id: str = None,
        device: str = "auto",
        load_in_4bit: bool = True,
        cache_dir: str = None
    ):
        """
        初始化分析器
        
        Args:
            model_id: HuggingFace模型ID
            device: 设备 ('auto', 'cuda', 'cpu', 'mps')
            load_in_4bit: 是否使用4-bit量化 (节省显存)
            cache_dir: 模型缓存目录
        """
        self.model_id = model_id or self.MODEL_ID
        self.device = self._get_device(device)
        self.load_in_4bit = load_in_4bit
        self.cache_dir = cache_dir
        
        self.model = None
        self.processor = None
        self._loaded = False
    
    def _get_device(self, device: str) -> str:
        """获取计算设备"""
        if device != "auto":
            return device
        
        if HAS_TORCH:
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
        return "cpu"
    
    def load_model(self):
        """加载模型 (延迟加载)"""
        if self._loaded:
            return
        
        if not HAS_TRANSFORMERS:
            raise ImportError("请安装 transformers: pip install transformers")
        
        if not HAS_TORCH:
            raise ImportError("请安装 PyTorch")
        
        logger.info(f"加载 FinLLaVA 模型: {self.model_id}")
        
        # 量化配置
        quantization_config = None
        if self.load_in_4bit and self.device == "cuda":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
        
        try:
            # 加载处理器
            self.processor = AutoProcessor.from_pretrained(
                self.model_id,
                cache_dir=self.cache_dir,
                trust_remote_code=True
            )
            
            # 加载模型
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                cache_dir=self.cache_dir,
                quantization_config=quantization_config,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            
            if self.device != "cuda":
                self.model = self.model.to(self.device)
            
            self._loaded = True
            logger.info("FinLLaVA 模型加载完成")
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise
    
    def analyze_chart(
        self,
        image_path: Union[str, Path, "Image.Image"],
        question: str = None,
        max_tokens: int = 512
    ) -> AnalysisResult:
        """
        分析K线图
        
        Args:
            image_path: 图片路径或PIL Image对象
            question: 自定义问题 (可选)
            max_tokens: 最大生成token数
            
        Returns:
            AnalysisResult 分析结果
        """
        self.load_model()
        
        # 加载图片
        if isinstance(image_path, (str, Path)):
            image = Image.open(image_path).convert("RGB")
        else:
            image = image_path
        
        # 默认问题
        if question is None:
            question = """Analyze this cryptocurrency candlestick chart and provide:
1. Current trend direction (bullish/bearish/neutral)
2. Key support and resistance levels
3. Notable chart patterns
4. Trading recommendation with confidence level (0-100%)
5. Risk assessment

Please be specific and provide actionable insights."""
        
        # 构建对话
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question}
                ]
            }
        ]
        
        # 处理输入
        inputs = self.processor(
            images=image,
            text=self.processor.apply_chat_template(messages, add_generation_prompt=True),
            return_tensors="pt"
        ).to(self.device)
        
        # 生成响应
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.processor.tokenizer.pad_token_id
            )
        
        # 解码响应
        response = self.processor.decode(outputs[0], skip_special_tokens=True)
        
        # 解析结果
        return self._parse_chart_response(response)
    
    def analyze_news(
        self,
        news_text: str,
        symbol: str = "BTC",
        max_tokens: int = 256
    ) -> AnalysisResult:
        """
        分析财经新闻
        
        Args:
            news_text: 新闻文本
            symbol: 相关币种
            max_tokens: 最大生成token数
            
        Returns:
            AnalysisResult 分析结果
        """
        self.load_model()
        
        prompt = f"""Analyze the following cryptocurrency news for {symbol} and provide:
1. Sentiment (bullish/bearish/neutral)
2. Impact level (high/medium/low)
3. Key takeaways
4. Trading implications

News: {news_text}

Please provide a concise analysis with actionable insights."""
        
        messages = [{"role": "user", "content": prompt}]
        
        inputs = self.processor(
            text=self.processor.apply_chat_template(messages, add_generation_prompt=True),
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.processor.tokenizer.pad_token_id
            )
        
        response = self.processor.decode(outputs[0], skip_special_tokens=True)
        
        return self._parse_news_response(response)
    
    def comprehensive_analysis(
        self,
        chart_image: Union[str, Path, "Image.Image"] = None,
        news_list: List[str] = None,
        market_data: Dict = None,
        symbol: str = "BTC"
    ) -> Dict:
        """
        综合多源信息分析
        
        Args:
            chart_image: K线图
            news_list: 新闻列表
            market_data: 市场数据
            symbol: 币种
            
        Returns:
            综合分析结果
        """
        results = {
            'symbol': symbol,
            'chart_analysis': None,
            'news_analysis': [],
            'overall_signal': 'neutral',
            'overall_confidence': 0.0,
            'recommendation': ''
        }
        
        signals = []
        confidences = []
        
        # 图表分析
        if chart_image is not None:
            try:
                chart_result = self.analyze_chart(chart_image)
                results['chart_analysis'] = chart_result.to_dict()
                signals.append(chart_result.signal)
                confidences.append(chart_result.confidence)
            except Exception as e:
                logger.error(f"图表分析失败: {e}")
        
        # 新闻分析
        if news_list:
            for news in news_list[:5]:  # 最多分析5条新闻
                try:
                    news_result = self.analyze_news(news, symbol)
                    results['news_analysis'].append(news_result.to_dict())
                    signals.append(news_result.signal)
                    confidences.append(news_result.confidence)
                except Exception as e:
                    logger.error(f"新闻分析失败: {e}")
        
        # 综合信号
        if signals:
            # 信号权重
            signal_scores = {'bullish': 1, 'neutral': 0, 'bearish': -1}
            weighted_score = sum(
                signal_scores.get(s, 0) * c 
                for s, c in zip(signals, confidences)
            ) / sum(confidences)
            
            if weighted_score > 0.3:
                results['overall_signal'] = 'bullish'
            elif weighted_score < -0.3:
                results['overall_signal'] = 'bearish'
            else:
                results['overall_signal'] = 'neutral'
            
            results['overall_confidence'] = np.mean(confidences)
            
            # 生成建议
            if results['overall_signal'] == 'bullish':
                results['recommendation'] = f"看涨 {symbol}，建议适量建仓或持有"
            elif results['overall_signal'] == 'bearish':
                results['recommendation'] = f"看跌 {symbol}，建议减仓或观望"
            else:
                results['recommendation'] = f"{symbol} 趋势不明，建议保持观望"
        
        return results
    
    def _parse_chart_response(self, response: str) -> AnalysisResult:
        """解析图表分析响应"""
        response_lower = response.lower()
        
        # 判断信号
        if 'bullish' in response_lower or '看涨' in response_lower:
            signal = 'bullish'
        elif 'bearish' in response_lower or '看跌' in response_lower:
            signal = 'bearish'
        else:
            signal = 'neutral'
        
        # 提取置信度
        confidence = 0.5
        import re
        conf_match = re.search(r'(\d+)\s*%', response)
        if conf_match:
            confidence = int(conf_match.group(1)) / 100
            confidence = min(1.0, max(0.0, confidence))
        
        # 提取关键点
        key_points = []
        lines = response.split('\n')
        for line in lines:
            line = line.strip()
            if line and (line.startswith('-') or line.startswith('•') or 
                        (len(line) > 1 and line[0].isdigit() and line[1] in '.)')):
                key_points.append(line.lstrip('-•0123456789.) '))
        
        return AnalysisResult(
            signal=signal,
            confidence=confidence,
            reasoning=response[:500],
            key_points=key_points[:5],
            raw_response=response
        )
    
    def _parse_news_response(self, response: str) -> AnalysisResult:
        """解析新闻分析响应"""
        return self._parse_chart_response(response)  # 使用相同的解析逻辑
    
    def unload_model(self):
        """卸载模型释放内存"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        self._loaded = False
        
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("模型已卸载")


class MockFinLLaVAAnalyzer:
    """
    模拟 FinLLaVA 分析器 (用于测试/无GPU环境)
    """
    
    def __init__(self, *args, **kwargs):
        logger.info("使用模拟 FinLLaVA 分析器")
    
    def load_model(self):
        pass
    
    def analyze_chart(self, image_path, question=None, max_tokens=512) -> AnalysisResult:
        """模拟图表分析"""
        import random
        signals = ['bullish', 'bearish', 'neutral']
        signal = random.choice(signals)
        confidence = random.uniform(0.5, 0.85)
        
        return AnalysisResult(
            signal=signal,
            confidence=confidence,
            reasoning=f"[模拟分析] 检测到{signal}信号，基于图表形态分析",
            key_points=[
                "支撑位: $90,000",
                "阻力位: $105,000",
                "成交量温和",
                "MACD显示动能转换"
            ],
            raw_response="[Mock Response] This is a simulated analysis."
        )
    
    def analyze_news(self, news_text, symbol="BTC", max_tokens=256) -> AnalysisResult:
        """模拟新闻分析"""
        import random
        
        # 简单的关键词情感分析
        positive_words = ['surge', 'rally', 'bullish', 'growth', 'adoption', 'breakthrough']
        negative_words = ['crash', 'bearish', 'decline', 'fear', 'regulation', 'ban']
        
        news_lower = news_text.lower()
        pos_count = sum(1 for w in positive_words if w in news_lower)
        neg_count = sum(1 for w in negative_words if w in news_lower)
        
        if pos_count > neg_count:
            signal = 'bullish'
        elif neg_count > pos_count:
            signal = 'bearish'
        else:
            signal = 'neutral'
        
        return AnalysisResult(
            signal=signal,
            confidence=random.uniform(0.5, 0.8),
            reasoning=f"[模拟分析] 新闻情感倾向: {signal}",
            key_points=["关键词分析完成", "情感因子已计算"],
            raw_response="[Mock Response] News analysis simulated."
        )
    
    def comprehensive_analysis(self, **kwargs) -> Dict:
        """模拟综合分析"""
        return {
            'symbol': kwargs.get('symbol', 'BTC'),
            'chart_analysis': self.analyze_chart(None).to_dict(),
            'news_analysis': [],
            'overall_signal': 'neutral',
            'overall_confidence': 0.6,
            'recommendation': '模拟建议: 保持观望'
        }
    
    def unload_model(self):
        pass


def get_analyzer(use_mock: bool = False, **kwargs) -> Union[FinLLaVAAnalyzer, MockFinLLaVAAnalyzer]:
    """
    获取分析器实例
    
    Args:
        use_mock: 是否使用模拟分析器
        
    Returns:
        分析器实例
    """
    if use_mock or not HAS_TRANSFORMERS or not HAS_TORCH:
        return MockFinLLaVAAnalyzer(**kwargs)
    return FinLLaVAAnalyzer(**kwargs)
