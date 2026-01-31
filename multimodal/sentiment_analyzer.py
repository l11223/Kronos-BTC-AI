"""
Kronos Pro 6.0 - 新闻情感分析器
使用 FinBERT 进行金融文本情感分析
"""

import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


@dataclass
class SentimentResult:
    """情感分析结果"""
    label: str  # 'positive', 'negative', 'neutral'
    score: float  # 置信度
    probabilities: Dict[str, float]  # 各类别概率
    text: str  # 原始文本
    
    def to_dict(self) -> Dict:
        return {
            'label': self.label,
            'score': self.score,
            'probabilities': self.probabilities,
            'text': self.text[:200]  # 截断
        }


class SentimentAnalyzer:
    """
    金融文本情感分析器
    
    使用 FinBERT 模型进行情感分析
    支持批量分析和聚合统计
    """
    
    # 预训练模型选项
    MODELS = {
        'finbert': 'ProsusAI/finbert',
        'finbert-tone': 'yiyanghkust/finbert-tone',
        'crypto-bert': 'ElKulako/cryptobert'
    }
    
    def __init__(
        self,
        model_name: str = 'finbert',
        device: str = 'auto',
        cache_dir: str = None
    ):
        """
        初始化情感分析器
        
        Args:
            model_name: 模型名称 ('finbert', 'finbert-tone', 'crypto-bert')
            device: 设备
            cache_dir: 缓存目录
        """
        self.model_name = model_name
        self.model_id = self.MODELS.get(model_name, model_name)
        self.device = self._get_device(device)
        self.cache_dir = cache_dir
        
        self.model = None
        self.tokenizer = None
        self._loaded = False
        
        # 标签映射
        self.label_map = {
            0: 'negative',
            1: 'neutral', 
            2: 'positive'
        }
    
    def _get_device(self, device: str) -> str:
        if device != 'auto':
            return device
        if HAS_TORCH:
            if torch.cuda.is_available():
                return 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return 'mps'
        return 'cpu'
    
    def load_model(self):
        """加载模型"""
        if self._loaded:
            return
        
        if not HAS_TRANSFORMERS or not HAS_TORCH:
            raise ImportError("请安装 transformers 和 torch")
        
        logger.info(f"加载情感分析模型: {self.model_id}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                cache_dir=self.cache_dir
            )
            
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_id,
                cache_dir=self.cache_dir
            ).to(self.device)
            
            self.model.eval()
            self._loaded = True
            logger.info("情感分析模型加载完成")
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise
    
    def analyze(self, text: str) -> SentimentResult:
        """
        分析单条文本
        
        Args:
            text: 待分析文本
            
        Returns:
            SentimentResult
        """
        self.load_model()
        
        # 预处理
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)
        
        # 推理
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)[0]
        
        # 解析结果
        probs_np = probs.cpu().numpy()
        pred_idx = int(np.argmax(probs_np))
        
        # 构建概率字典
        probabilities = {}
        for idx, label in self.label_map.items():
            if idx < len(probs_np):
                probabilities[label] = float(probs_np[idx])
        
        return SentimentResult(
            label=self.label_map.get(pred_idx, 'neutral'),
            score=float(probs_np[pred_idx]),
            probabilities=probabilities,
            text=text
        )
    
    def analyze_batch(self, texts: List[str], batch_size: int = 16) -> List[SentimentResult]:
        """
        批量分析
        
        Args:
            texts: 文本列表
            batch_size: 批次大小
            
        Returns:
            SentimentResult列表
        """
        self.load_model()
        
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            inputs = self.tokenizer(
                batch_texts,
                return_tensors='pt',
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=1)
            
            for j, (text, prob) in enumerate(zip(batch_texts, probs)):
                probs_np = prob.cpu().numpy()
                pred_idx = int(np.argmax(probs_np))
                
                probabilities = {}
                for idx, label in self.label_map.items():
                    if idx < len(probs_np):
                        probabilities[label] = float(probs_np[idx])
                
                results.append(SentimentResult(
                    label=self.label_map.get(pred_idx, 'neutral'),
                    score=float(probs_np[pred_idx]),
                    probabilities=probabilities,
                    text=text
                ))
        
        return results
    
    def aggregate_sentiment(self, results: List[SentimentResult]) -> Dict:
        """
        聚合情感分析结果
        
        Args:
            results: 分析结果列表
            
        Returns:
            聚合统计
        """
        if not results:
            return {
                'overall': 'neutral',
                'score': 0.0,
                'counts': {'positive': 0, 'negative': 0, 'neutral': 0},
                'avg_probabilities': {}
            }
        
        counts = {'positive': 0, 'negative': 0, 'neutral': 0}
        prob_sums = {'positive': 0.0, 'negative': 0.0, 'neutral': 0.0}
        
        for r in results:
            counts[r.label] = counts.get(r.label, 0) + 1
            for k, v in r.probabilities.items():
                prob_sums[k] = prob_sums.get(k, 0) + v
        
        # 计算平均概率
        n = len(results)
        avg_probs = {k: v / n for k, v in prob_sums.items()}
        
        # 确定整体情感
        overall = max(avg_probs, key=avg_probs.get)
        
        # 计算情感得分 (-1 到 1)
        score = (avg_probs.get('positive', 0) - avg_probs.get('negative', 0))
        
        return {
            'overall': overall,
            'score': score,
            'counts': counts,
            'avg_probabilities': avg_probs,
            'total_analyzed': n
        }
    
    def unload_model(self):
        """卸载模型"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        self._loaded = False
        
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()


class MockSentimentAnalyzer:
    """模拟情感分析器"""
    
    def __init__(self, *args, **kwargs):
        logger.info("使用模拟情感分析器")
    
    def load_model(self):
        pass
    
    def analyze(self, text: str) -> SentimentResult:
        """简单的关键词情感分析"""
        import random
        
        positive = ['bullish', 'surge', 'rally', 'growth', 'adoption', 'breakthrough', 'gain', 'rise']
        negative = ['bearish', 'crash', 'decline', 'fear', 'regulation', 'ban', 'loss', 'fall']
        
        text_lower = text.lower()
        pos = sum(1 for w in positive if w in text_lower)
        neg = sum(1 for w in negative if w in text_lower)
        
        if pos > neg:
            label = 'positive'
        elif neg > pos:
            label = 'negative'
        else:
            label = 'neutral'
        
        score = random.uniform(0.5, 0.9)
        
        return SentimentResult(
            label=label,
            score=score,
            probabilities={
                'positive': 0.5 + (0.3 if label == 'positive' else -0.1),
                'negative': 0.2 + (0.3 if label == 'negative' else -0.1),
                'neutral': 0.3
            },
            text=text
        )
    
    def analyze_batch(self, texts: List[str], batch_size: int = 16) -> List[SentimentResult]:
        return [self.analyze(t) for t in texts]
    
    def aggregate_sentiment(self, results: List[SentimentResult]) -> Dict:
        if not results:
            return {'overall': 'neutral', 'score': 0.0, 'counts': {}, 'avg_probabilities': {}}
        
        counts = {}
        for r in results:
            counts[r.label] = counts.get(r.label, 0) + 1
        
        overall = max(counts, key=counts.get)
        
        return {
            'overall': overall,
            'score': 0.3 if overall == 'positive' else (-0.3 if overall == 'negative' else 0),
            'counts': counts,
            'avg_probabilities': {'positive': 0.4, 'negative': 0.3, 'neutral': 0.3}
        }
    
    def unload_model(self):
        pass


def get_sentiment_analyzer(use_mock: bool = False, **kwargs):
    """获取情感分析器"""
    if use_mock or not HAS_TRANSFORMERS or not HAS_TORCH:
        return MockSentimentAnalyzer(**kwargs)
    return SentimentAnalyzer(**kwargs)
