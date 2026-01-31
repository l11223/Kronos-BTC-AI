"""
Kronos BTC 终极预测系统 - API 配置管理
安全加载和管理所有 API 密钥
"""

import os
import logging
from pathlib import Path
from typing import Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# 尝试加载 dotenv
try:
    from dotenv import load_dotenv
    HAS_DOTENV = True
except ImportError:
    HAS_DOTENV = False
    logger.warning("python-dotenv 未安装，请手动设置环境变量")


@dataclass
class BitgetConfig:
    """Bitget 交易所配置"""
    api_key: str
    secret: str
    passphrase: str
    
    @property
    def is_valid(self) -> bool:
        return bool(self.api_key and self.secret and self.passphrase)


@dataclass  
class AIModelConfig:
    """AI 模型配置"""
    groq_api_key: str
    groq_model: str
    glm4_api_key: str
    deepseek_api_key: str
    
    @property
    def has_groq(self) -> bool:
        return bool(self.groq_api_key)
    
    @property
    def has_glm4(self) -> bool:
        return bool(self.glm4_api_key)
    
    @property
    def has_deepseek(self) -> bool:
        return bool(self.deepseek_api_key)


class ConfigManager:
    """
    配置管理器
    
    功能:
    - 从 .env 文件加载配置
    - 安全获取 API 密钥
    - 配置验证
    """
    
    def __init__(self, env_path: str = None):
        """
        初始化配置管理器
        
        Args:
            env_path: .env 文件路径 (默认项目根目录)
        """
        self._loaded = False
        self.env_path = env_path
        
        # 配置对象
        self._bitget: Optional[BitgetConfig] = None
        self._ai: Optional[AIModelConfig] = None
        
        # 加载配置
        self._load_env()
    
    def _load_env(self):
        """加载环境变量"""
        if self._loaded:
            return
        
        if HAS_DOTENV:
            # 查找 .env 文件
            if self.env_path:
                env_file = Path(self.env_path)
            else:
                # 从当前文件向上查找
                current = Path(__file__).parent
                for _ in range(3):  # 最多向上3层
                    env_file = current / '.env'
                    if env_file.exists():
                        break
                    current = current.parent
            
            if env_file.exists():
                load_dotenv(env_file)
                logger.info(f"已加载配置文件: {env_file}")
            else:
                logger.warning(".env 文件不存在")
        
        self._loaded = True
    
    @property
    def bitget(self) -> BitgetConfig:
        """获取 Bitget 配置"""
        if self._bitget is None:
            self._bitget = BitgetConfig(
                api_key=os.getenv('BITGET_API_KEY', ''),
                secret=os.getenv('BITGET_SECRET', ''),
                passphrase=os.getenv('BITGET_PASSPHRASE', '')
            )
        return self._bitget
    
    @property
    def ai(self) -> AIModelConfig:
        """获取 AI 模型配置"""
        if self._ai is None:
            self._ai = AIModelConfig(
                groq_api_key=os.getenv('GROQ_API_KEY', ''),
                groq_model=os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile'),
                glm4_api_key=os.getenv('GLM4_API_KEY', ''),
                deepseek_api_key=os.getenv('DEEPSEEK_API_KEY', '')
            )
        return self._ai
    
    @property
    def default_exchange(self) -> str:
        """默认交易所"""
        return os.getenv('DEFAULT_EXCHANGE', 'bitget')
    
    @property
    def log_level(self) -> str:
        """日志级别"""
        return os.getenv('LOG_LEVEL', 'INFO')
    
    def get_exchange_config(self, exchange_id: str) -> Dict:
        """
        获取交易所配置
        
        Args:
            exchange_id: 交易所 ID
            
        Returns:
            配置字典
        """
        if exchange_id == 'bitget':
            return {
                'apiKey': self.bitget.api_key,
                'secret': self.bitget.secret,
                'password': self.bitget.passphrase,
                'enableRateLimit': True,
                'options': {'defaultType': 'spot'}
            }
        
        # 其他交易所使用公共 API
        return {
            'enableRateLimit': True,
            'options': {'defaultType': 'spot'}
        }
    
    def validate(self) -> Dict[str, bool]:
        """验证所有配置"""
        return {
            'bitget': self.bitget.is_valid,
            'groq': self.ai.has_groq,
            'glm4': self.ai.has_glm4,
            'deepseek': self.ai.has_deepseek
        }
    
    def print_status(self):
        """打印配置状态"""
        status = self.validate()
        print("\n=== API 配置状态 ===")
        for name, valid in status.items():
            icon = "✓" if valid else "✗"
            print(f"  {icon} {name.upper()}: {'已配置' if valid else '未配置'}")
        print()


# 全局配置实例
_config: Optional[ConfigManager] = None


def get_config() -> ConfigManager:
    """获取全局配置实例"""
    global _config
    if _config is None:
        _config = ConfigManager()
    return _config


def reload_config(env_path: str = None):
    """重新加载配置"""
    global _config
    _config = ConfigManager(env_path)
    return _config
