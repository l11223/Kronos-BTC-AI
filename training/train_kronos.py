"""
Kronos Pro 6.0 - 统一模型训练脚本
支持单币种和多币种训练，自动检测设备，支持断点续传

用法:
    python train_kronos.py --config configs/config_btc_1h.yaml
    python train_kronos.py --config configs/config_multi_4h.yaml --resume
"""

import os
import sys
import json
import time
import yaml
import random
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from model import Kronos, KronosTokenizer

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TrainingConfig:
    """训练配置加载器"""
    
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.exp_name = self.config.get('exp_name', 'kronos_v6')
        self._parse_config()
    
    def _parse_config(self):
        """解析配置"""
        # 数据配置
        data_cfg = self.config.get('data', {})
        self.data_path = data_cfg.get('data_path')
        self.data_paths = data_cfg.get('data_paths', [])
        self.lookback_window = data_cfg.get('lookback_window', 168)
        self.predict_window = data_cfg.get('predict_window', 24)
        self.clip = data_cfg.get('clip', 5.0)
        self.seed = data_cfg.get('seed', 42)
        self.train_ratio = data_cfg.get('train_ratio', 0.7)
        self.val_ratio = data_cfg.get('val_ratio', 0.15)
        self.test_ratio = data_cfg.get('test_ratio', 0.15)
        self.multi_asset = data_cfg.get('multi_asset', False)
        
        # 训练配置
        train_cfg = self.config.get('training', {})
        self.epochs = train_cfg.get('basemodel_epochs', 20)
        self.batch_size = train_cfg.get('batch_size', 32)
        self.num_workers = train_cfg.get('num_workers', 4)
        self.learning_rate = train_cfg.get('predictor_learning_rate', 4e-5)
        self.adam_beta1 = train_cfg.get('adam_beta1', 0.9)
        self.adam_beta2 = train_cfg.get('adam_beta2', 0.999)
        self.weight_decay = train_cfg.get('adam_weight_decay', 0.01)
        self.log_interval = train_cfg.get('log_interval', 100)
        self.eval_interval = train_cfg.get('eval_interval', 500)
        self.save_interval = train_cfg.get('save_interval', 1000)
        
        # 预训练配置
        pretrained_cfg = self.config.get('pretrained', {})
        self.use_pretrained = pretrained_cfg.get('use_pretrained', True)
        self.tokenizer_path = pretrained_cfg.get('tokenizer_path', 'shiyu-coder/Kronos-tokenizer')
        self.predictor_path = pretrained_cfg.get('predictor_path', 'shiyu-coder/Kronos-small')
        
        # 保存配置
        save_cfg = self.config.get('save', {})
        self.save_base = save_cfg.get('base_path', './models')
        self.save_tokenizer = save_cfg.get('tokenizer_path', './models/tokenizer')
        self.save_model = save_cfg.get('model_path', './models/model')
        self.log_path = save_cfg.get('log_path', './models/logs')
        
        # 硬件配置
        hw_cfg = self.config.get('hardware', {})
        self.device_config = hw_cfg.get('device', 'auto')
        self.mixed_precision = hw_cfg.get('mixed_precision', True)
        self.gradient_checkpointing = hw_cfg.get('gradient_checkpointing', False)


class KronosDataset(Dataset):
    """Kronos训练数据集"""
    
    def __init__(
        self,
        data_path: str,
        data_type: str = 'train',
        lookback_window: int = 168,
        predict_window: int = 24,
        clip: float = 5.0,
        seed: int = 42,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ):
        self.data_path = data_path
        self.data_type = data_type
        self.lookback_window = lookback_window
        self.predict_window = predict_window
        self.window = lookback_window + predict_window + 1
        self.clip = clip
        self.seed = seed
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        
        self.feature_list = ['open', 'high', 'low', 'close', 'volume', 'amount']
        self.time_feature_list = ['minute', 'hour', 'weekday', 'day', 'month']
        
        self.rng = random.Random(seed)
        self._load_data()
        self._split_data()
        
        self.n_samples = max(0, len(self.data) - self.window + 1)
        logger.info(f"[{data_type.upper()}] 样本数: {self.n_samples}")
    
    def _load_data(self):
        """加载数据"""
        df = pd.read_csv(self.data_path)
        
        # 确保时间戳列存在
        if 'timestamps' in df.columns:
            df['timestamps'] = pd.to_datetime(df['timestamps'])
            df = df.sort_values('timestamps').reset_index(drop=True)
            self.timestamps = df['timestamps'].copy()
        else:
            self.timestamps = pd.Series(range(len(df)))
        
        # 添加时间特征（如果不存在）
        if 'minute' not in df.columns:
            if 'timestamps' in df.columns:
                df['minute'] = df['timestamps'].dt.minute
                df['hour'] = df['timestamps'].dt.hour
                df['weekday'] = df['timestamps'].dt.weekday
                df['day'] = df['timestamps'].dt.day
                df['month'] = df['timestamps'].dt.month
            else:
                for col in self.time_feature_list:
                    df[col] = 0
        
        # 检查必要的列
        for col in self.feature_list:
            if col not in df.columns:
                if col == 'amount' and 'volume' in df.columns:
                    df['amount'] = df['volume'] * df['close']
                else:
                    raise ValueError(f"缺少必要列: {col}")
        
        self.data = df[self.feature_list + self.time_feature_list].copy()
        
        # 填充缺失值
        self.data = self.data.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        logger.info(f"数据加载完成: {len(df)} 条记录")
    
    def _split_data(self):
        """按时间分割数据"""
        total = len(self.data)
        train_end = int(total * self.train_ratio)
        val_end = int(total * (self.train_ratio + self.val_ratio))
        
        if self.data_type == 'train':
            self.data = self.data.iloc[:train_end].copy()
            self.timestamps = self.timestamps.iloc[:train_end].copy()
        elif self.data_type == 'val':
            self.data = self.data.iloc[train_end:val_end].copy()
            self.timestamps = self.timestamps.iloc[train_end:val_end].copy()
        elif self.data_type == 'test':
            self.data = self.data.iloc[val_end:].copy()
            self.timestamps = self.timestamps.iloc[val_end:].copy()
        
        self.data = self.data.reset_index(drop=True)
    
    def set_epoch(self, epoch: int):
        """设置epoch用于随机采样"""
        self.rng.seed(self.seed + epoch)
        self.current_epoch = epoch
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        max_start = len(self.data) - self.window
        if max_start <= 0:
            raise ValueError("数据长度不足")
        
        # 训练时随机采样，验证/测试时顺序采样
        if self.data_type == 'train':
            epoch = getattr(self, 'current_epoch', 0)
            start_idx = (idx * 9973 + (epoch + 1) * 104729) % (max_start + 1)
        else:
            start_idx = idx % (max_start + 1)
        
        end_idx = start_idx + self.window
        window_data = self.data.iloc[start_idx:end_idx]
        
        # 提取特征
        x = window_data[self.feature_list].values.astype(np.float32)
        x_stamp = window_data[self.time_feature_list].values.astype(np.float32)
        
        # 归一化
        x_mean, x_std = np.mean(x, axis=0), np.std(x, axis=0)
        x = (x - x_mean) / (x_std + 1e-5)
        x = np.clip(x, -self.clip, self.clip)
        
        return torch.from_numpy(x), torch.from_numpy(x_stamp)


class MultiAssetDataset(Dataset):
    """多币种数据集"""
    
    def __init__(
        self,
        data_paths: List[str],
        data_type: str = 'train',
        **kwargs
    ):
        self.datasets = []
        self.total_samples = 0
        self.dataset_offsets = [0]
        
        for path in data_paths:
            if os.path.exists(path):
                ds = KronosDataset(path, data_type, **kwargs)
                self.datasets.append(ds)
                self.total_samples += len(ds)
                self.dataset_offsets.append(self.total_samples)
        
        logger.info(f"多币种数据集: {len(self.datasets)} 个资产, {self.total_samples} 总样本")
    
    def set_epoch(self, epoch: int):
        for ds in self.datasets:
            ds.set_epoch(epoch)
    
    def __len__(self):
        return self.total_samples
    
    def __getitem__(self, idx):
        # 找到对应的数据集
        for i, offset in enumerate(self.dataset_offsets[:-1]):
            if idx < self.dataset_offsets[i + 1]:
                local_idx = idx - offset
                return self.datasets[i][local_idx]
        
        raise IndexError(f"索引超出范围: {idx}")


def get_device(device_config: str = 'auto') -> torch.device:
    """获取计算设备"""
    if device_config == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    return torch.device(device_config)


def load_or_init_model(config: TrainingConfig, device: torch.device) -> Tuple[Kronos, KronosTokenizer]:
    """加载或初始化模型"""
    if config.use_pretrained:
        logger.info(f"加载预训练模型: {config.predictor_path}")
        try:
            tokenizer = KronosTokenizer.from_pretrained(config.tokenizer_path)
            model = Kronos.from_pretrained(config.predictor_path)
            logger.info("预训练模型加载成功")
        except Exception as e:
            logger.warning(f"加载预训练模型失败: {e}, 使用默认配置初始化")
            tokenizer, model = init_from_config(config)
    else:
        tokenizer, model = init_from_config(config)
    
    tokenizer = tokenizer.to(device)
    model = model.to(device)
    
    param_count = sum(p.numel() for p in model.parameters())
    logger.info(f"模型参数量: {param_count:,}")
    
    return model, tokenizer


def init_from_config(config: TrainingConfig) -> Tuple[Kronos, KronosTokenizer]:
    """从配置初始化模型"""
    model_cfg = config.config.get('model', {})
    tok_cfg = config.config.get('tokenizer', {})
    
    tokenizer = KronosTokenizer(
        d_in=tok_cfg.get('d_in', 6),
        d_model=tok_cfg.get('d_model', 256),
        n_heads=tok_cfg.get('n_heads', 4),
        ff_dim=tok_cfg.get('ff_dim', 512),
        n_enc_layers=tok_cfg.get('n_enc_layers', 4),
        n_dec_layers=tok_cfg.get('n_dec_layers', 4),
        ffn_dropout_p=tok_cfg.get('ffn_dropout_p', 0.0),
        attn_dropout_p=tok_cfg.get('attn_dropout_p', 0.0),
        resid_dropout_p=tok_cfg.get('resid_dropout_p', 0.0),
        s1_bits=tok_cfg.get('s1_bits', 10),
        s2_bits=tok_cfg.get('s2_bits', 10),
        beta=tok_cfg.get('beta', 0.05),
        gamma0=tok_cfg.get('gamma0', 1.0),
        gamma=tok_cfg.get('gamma', 1.1),
        zeta=tok_cfg.get('zeta', 0.05),
        group_size=tok_cfg.get('group_size', 4)
    )
    
    model = Kronos(
        s1_bits=model_cfg.get('s1_bits', 10),
        s2_bits=model_cfg.get('s2_bits', 10),
        n_layers=model_cfg.get('n_layers', 12),
        d_model=model_cfg.get('d_model', 832),
        n_heads=model_cfg.get('n_heads', 16),
        ff_dim=model_cfg.get('ff_dim', 2048),
        ffn_dropout_p=model_cfg.get('ffn_dropout_p', 0.2),
        attn_dropout_p=model_cfg.get('attn_dropout_p', 0.0),
        resid_dropout_p=model_cfg.get('resid_dropout_p', 0.2),
        token_dropout_p=model_cfg.get('token_dropout_p', 0.0),
        learn_te=model_cfg.get('learn_te', True)
    )
    
    return model, tokenizer


def create_dataloaders(config: TrainingConfig) -> Tuple[DataLoader, DataLoader]:
    """创建数据加载器"""
    ds_kwargs = {
        'lookback_window': config.lookback_window,
        'predict_window': config.predict_window,
        'clip': config.clip,
        'seed': config.seed,
        'train_ratio': config.train_ratio,
        'val_ratio': config.val_ratio,
        'test_ratio': config.test_ratio
    }
    
    if config.multi_asset and config.data_paths:
        train_ds = MultiAssetDataset(config.data_paths, 'train', **ds_kwargs)
        val_ds = MultiAssetDataset(config.data_paths, 'val', **ds_kwargs)
    else:
        train_ds = KronosDataset(config.data_path, 'train', **ds_kwargs)
        val_ds = KronosDataset(config.data_path, 'val', **ds_kwargs)
    
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def train_epoch(
    model: Kronos,
    tokenizer: KronosTokenizer,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epoch: int,
    config: TrainingConfig,
    scaler=None
) -> float:
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    if hasattr(train_loader.dataset, 'set_epoch'):
        train_loader.dataset.set_epoch(epoch)
    
    for batch_idx, (batch_x, batch_x_stamp) in enumerate(train_loader):
        batch_x = batch_x.to(device, non_blocking=True)
        batch_x_stamp = batch_x_stamp.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        with torch.no_grad():
            token_seq_0, token_seq_1 = tokenizer.encode(batch_x, half=True)
        
        token_in = [token_seq_0[:, :-1], token_seq_1[:, :-1]]
        token_out = [token_seq_0[:, 1:], token_seq_1[:, 1:]]
        
        if scaler is not None and config.mixed_precision:
            with torch.amp.autocast('cuda'):
                logits = model(token_in[0], token_in[1], batch_x_stamp[:, :-1, :])
                loss, _, _ = model.head.compute_loss(logits[0], logits[1], token_out[0], token_out[1])
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(token_in[0], token_in[1], batch_x_stamp[:, :-1, :])
            loss, _, _ = model.head.compute_loss(logits[0], logits[1], token_out[0], token_out[1])
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
        
        if scheduler is not None:
            scheduler.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        if (batch_idx + 1) % config.log_interval == 0:
            avg_loss = total_loss / num_batches
            lr = optimizer.param_groups[0]['lr']
            logger.info(f"Epoch {epoch+1} [{batch_idx+1}/{len(train_loader)}] Loss: {avg_loss:.4f} LR: {lr:.2e}")
    
    return total_loss / num_batches if num_batches > 0 else 0.0


@torch.no_grad()
def validate(
    model: Kronos,
    tokenizer: KronosTokenizer,
    val_loader: DataLoader,
    device: torch.device
) -> float:
    """验证"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    for batch_x, batch_x_stamp in val_loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_x_stamp = batch_x_stamp.to(device, non_blocking=True)
        
        token_seq_0, token_seq_1 = tokenizer.encode(batch_x, half=True)
        token_in = [token_seq_0[:, :-1], token_seq_1[:, :-1]]
        token_out = [token_seq_0[:, 1:], token_seq_1[:, 1:]]
        
        logits = model(token_in[0], token_in[1], batch_x_stamp[:, :-1, :])
        loss, _, _ = model.head.compute_loss(logits[0], logits[1], token_out[0], token_out[1])
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def save_checkpoint(
    model: Kronos,
    tokenizer: KronosTokenizer,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    config: TrainingConfig,
    is_best: bool = False
):
    """保存检查点"""
    save_dir = Path(config.save_model)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'best_val_loss': best_val_loss,
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config.config
    }
    
    # 保存最新检查点
    torch.save(checkpoint, save_dir / 'latest_checkpoint.pt')
    model.save_pretrained(save_dir / 'latest')
    
    # 保存最佳模型
    if is_best:
        torch.save(checkpoint, save_dir / 'best_checkpoint.pt')
        model.save_pretrained(save_dir / 'best')
        tokenizer.save_pretrained(Path(config.save_tokenizer))
        logger.info(f"保存最佳模型: val_loss={best_val_loss:.4f}")


def load_checkpoint(
    model: Kronos,
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig
) -> Tuple[int, float]:
    """加载检查点"""
    checkpoint_path = Path(config.save_model) / 'latest_checkpoint.pt'
    
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # 加载模型权重
        model_path = Path(config.save_model) / 'latest'
        if model_path.exists():
            model.load_state_dict(
                Kronos.from_pretrained(str(model_path)).state_dict()
            )
        
        logger.info(f"恢复训练: epoch={checkpoint['epoch']}, best_val_loss={checkpoint['best_val_loss']:.4f}")
        return checkpoint['epoch'], checkpoint['best_val_loss']
    
    return 0, float('inf')


def main():
    parser = argparse.ArgumentParser(description='Kronos Pro 6.0 模型训练')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--resume', action='store_true', help='断点续传')
    parser.add_argument('--epochs', type=int, default=None, help='覆盖训练轮数')
    parser.add_argument('--batch-size', type=int, default=None, help='覆盖batch size')
    parser.add_argument('--lr', type=float, default=None, help='覆盖学习率')
    
    args = parser.parse_args()
    
    # 加载配置
    config = TrainingConfig(args.config)
    
    # 覆盖配置
    if args.epochs:
        config.epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.learning_rate = args.lr
    
    # 设置随机种子
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    
    # 获取设备
    device = get_device(config.device_config)
    logger.info(f"使用设备: {device}")
    
    # 加载模型
    model, tokenizer = load_or_init_model(config, device)
    
    # 创建数据加载器
    train_loader, val_loader = create_dataloaders(config)
    
    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        weight_decay=config.weight_decay
    )
    
    # 学习率调度器
    scheduler = OneCycleLR(
        optimizer,
        max_lr=config.learning_rate,
        steps_per_epoch=len(train_loader),
        epochs=config.epochs,
        pct_start=0.03,
        div_factor=10
    )
    
    # 混合精度
    scaler = None
    if config.mixed_precision and device.type == 'cuda':
        scaler = torch.amp.GradScaler('cuda')
    
    # 断点续传
    start_epoch = 0
    best_val_loss = float('inf')
    
    if args.resume:
        start_epoch, best_val_loss = load_checkpoint(model, optimizer, config)
    
    # 训练循环
    logger.info(f"开始训练: {config.exp_name}")
    logger.info(f"Epochs: {config.epochs}, Batch Size: {config.batch_size}, LR: {config.learning_rate}")
    
    for epoch in range(start_epoch, config.epochs):
        epoch_start = time.time()
        
        # 训练
        train_loss = train_epoch(
            model, tokenizer, train_loader, optimizer, scheduler,
            device, epoch, config, scaler
        )
        
        # 验证
        val_loss = validate(model, tokenizer, val_loader, device)
        
        epoch_time = time.time() - epoch_start
        
        logger.info(
            f"Epoch {epoch+1}/{config.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )
        
        # 保存检查点
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
        
        save_checkpoint(model, tokenizer, optimizer, epoch, best_val_loss, config, is_best)
    
    logger.info(f"训练完成! 最佳验证损失: {best_val_loss:.4f}")
    logger.info(f"模型保存位置: {config.save_model}")


if __name__ == '__main__':
    main()
