#!/usr/bin/env python3
"""
Kronos BTC 终极预测系统 - 主入口

用法:
    python main.py --mode predict        # 生成预测信号
    python main.py --mode backtest       # 完整回测分析
    python main.py --mode download       # 下载/更新数据
    python main.py --mode train-linear   # 训练 DLinear/NLinear
    python main.py --mode server         # 启动 Web 服务
    python main.py --mode report         # 生成分析报告
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

import yaml
import numpy as np
import pandas as pd


# 配置日志
def setup_logging(level: str = "INFO", log_file: str = None):
    """设置日志"""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    handlers = [logging.StreamHandler()]
    if log_file:
        log_dir = Path(log_file).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=log_format,
        handlers=handlers
    )


def load_config(config_path: str = None) -> dict:
    """加载配置文件"""
    if config_path is None:
        config_path = Path(__file__).parent / "config" / "btc_ultimate.yaml"
    
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def run_download(config: dict):
    """下载数据"""
    from data import BTCDataManager
    
    print("=" * 50)
    print("    Kronos BTC 终极预测系统 - 数据下载")
    print("=" * 50)
    
    data_config = config.get('data', {})
    manager = BTCDataManager(cache_dir=data_config.get('cache_dir', './data/cache'))
    
    years = data_config.get('history_years', 2)
    timeframes = data_config.get('timeframes', ['1h', '4h', '1d'])
    
    print(f"\n下载 BTC 历史数据 ({years} 年)...")
    print(f"周期: {timeframes}")
    
    results = manager.download_history(years=years, timeframes=timeframes)
    
    print("\n下载完成:")
    for tf, df in results.items():
        print(f"  {tf}: {len(df)} 条数据")
    
    return results


def run_predict(config: dict):
    """运行预测"""
    from data import BTCDataManager, DataProcessor
    from core import UltimateEnsembleEngine
    from risk import RiskManager
    
    print("=" * 50)
    print("    Kronos BTC 终极预测系统 - 预测模式")
    print("=" * 50)
    
    # 加载数据
    data_config = config.get('data', {})
    manager = BTCDataManager(cache_dir=data_config.get('cache_dir', './data/cache'))
    processor = DataProcessor()
    
    print("\n加载数据...")
    
    # 加载各周期数据
    timeframes = data_config.get('timeframes', ['1h', '4h', '1d'])
    multi_tf_data = {}
    
    for tf in timeframes:
        df = manager.get_data(tf)
        if not df.empty:
            df = processor.process(df)
            multi_tf_data[tf] = df
            print(f"  {tf}: {len(df)} 条")
    
    if '1h' not in multi_tf_data:
        print("错误: 无法加载 1h 数据")
        return
    
    # 初始化引擎
    print("\n初始化六维融合引擎...")
    engine = UltimateEnsembleEngine(config)
    
    # 生成预测
    print("\n生成预测信号...")
    df = multi_tf_data['1h']
    result = engine.generate_signal(df, multi_tf_data)
    
    # 显示结果
    print("\n" + "=" * 50)
    print("    预测结果")
    print("=" * 50)
    print(f"\n方向:     {result['direction'].upper()}")
    print(f"置信度:   {result['confidence']:.1%}")
    print(f"综合得分: {result['score']:.3f}")
    print(f"市场状态: {result['market_regime']}")
    print(f"建议:     {result['recommendation']}")
    
    print("\n各维度得分:")
    for name, score in result['scores'].items():
        print(f"  {name:12s}: {score:+.3f}")
    
    print("\n当前权重:")
    for name, weight in result['weights'].items():
        print(f"  {name:12s}: {weight:.2%}")
    
    # 风险评估
    risk_config = config.get('risk', {})
    risk_manager = RiskManager(
        max_position=risk_config.get('max_position', 0.25),
        stop_loss_pct=risk_config.get('stop_loss', 0.05)
    )
    
    current_price = df['close'].iloc[-1]
    position = risk_manager.calculate_position(result['confidence'], 10000)
    stops = risk_manager.get_stop_loss_price(current_price, result['direction'])
    
    print(f"\n风控建议:")
    print(f"  当前价格:   ${current_price:,.2f}")
    print(f"  建议仓位:   ${position:,.2f}")
    print(f"  固定止损:   ${stops['fixed']:,.2f}")
    if 'atr' in stops:
        print(f"  ATR止损:    ${stops['atr']:,.2f}")
    
    return result


def run_backtest(config: dict):
    """运行回测"""
    from data import BTCDataManager, DataProcessor
    from backtest import BacktestEngine, WalkForwardValidator, MonteCarloSimulator
    from indicators import TechnicalAnalyzer
    
    print("=" * 50)
    print("    Kronos BTC 终极预测系统 - 回测模式")
    print("=" * 50)
    
    # 加载数据
    data_config = config.get('data', {})
    manager = BTCDataManager(cache_dir=data_config.get('cache_dir', './data/cache'))
    processor = DataProcessor()
    
    print("\n加载数据...")
    df = manager.get_data('1h')
    
    if df.empty:
        print("错误: 无数据可用，请先下载数据")
        return
    
    df = processor.process(df)
    print(f"数据量: {len(df)} 条")
    
    # 生成简单信号 (用于演示)
    print("\n生成交易信号...")
    tech = TechnicalAnalyzer()
    
    signals = []
    for i in range(100, len(df)):
        chunk = df.iloc[:i]
        analysis = tech.analyze(chunk)
        if analysis['tech_score'] > 30:
            signals.append(1)  # 做多
        elif analysis['tech_score'] < -30:
            signals.append(-1)  # 做空
        else:
            signals.append(0)
    
    df = df.iloc[100:].copy()
    df['signal'] = signals
    
    # 基础回测
    print("\n运行基础回测...")
    bt_config = config.get('backtest', {})
    engine = BacktestEngine(
        initial_cash=bt_config.get('initial_cash', 10000),
        fee_rate=bt_config.get('fee_rate', 0.001),
        slippage=bt_config.get('slippage', 0.0005)
    )
    
    result = engine.run_from_signals(df)
    print(engine.generate_report(result))
    
    # Walk-Forward 验证
    print("\n运行 Walk-Forward 验证...")
    wf_config = bt_config.get('walk_forward', {})
    validator = WalkForwardValidator(
        train_period=wf_config.get('train_period', '1Y'),
        test_period=wf_config.get('test_period', '3M'),
        n_splits=wf_config.get('n_splits', 8)
    )
    
    def simple_strategy(train_data):
        return {}
    
    def simple_backtest(test_data, params):
        test_data = test_data.copy()
        tech = TechnicalAnalyzer()
        signals = []
        for i in range(50, len(test_data)):
            chunk = test_data.iloc[:i]
            analysis = tech.analyze(chunk)
            if analysis['tech_score'] > 30:
                signals.append(1)
            elif analysis['tech_score'] < -30:
                signals.append(-1)
            else:
                signals.append(0)
        
        test_data = test_data.iloc[50:].copy()
        test_data['signal'] = signals
        return engine.run_from_signals(test_data)
    
    wf_result = validator.validate(df, simple_strategy, simple_backtest)
    print(validator.generate_report(wf_result))
    
    # Monte Carlo
    print("\n运行 Monte Carlo 模拟...")
    mc_config = bt_config.get('monte_carlo', {})
    simulator = MonteCarloSimulator(
        n_simulations=mc_config.get('n_simulations', 1000),
        confidence_level=mc_config.get('confidence_level', 0.95)
    )
    
    returns = df['close'].pct_change().dropna().values
    mc_result = simulator.simulate(returns)
    print(simulator.generate_report(mc_result))
    
    return {
        'basic': result,
        'walk_forward': wf_result,
        'monte_carlo': mc_result
    }


def run_train_linear(config: dict):
    """训练线性模型"""
    from data import BTCDataManager, DataProcessor
    from core import LinearEnsemble
    
    print("=" * 50)
    print("    Kronos BTC 终极预测系统 - 训练线性模型")
    print("=" * 50)
    
    # 加载数据
    data_config = config.get('data', {})
    manager = BTCDataManager(cache_dir=data_config.get('cache_dir', './data/cache'))
    processor = DataProcessor()
    
    print("\n加载数据...")
    df = manager.get_data('1h')
    
    if df.empty:
        print("错误: 无数据可用")
        return
    
    df = processor.process(df)
    print(f"数据量: {len(df)} 条")
    
    # 训练
    models_config = config.get('models', {})
    dlinear_config = models_config.get('dlinear', {})
    
    print("\n初始化 DLinear + NLinear...")
    linear = LinearEnsemble(
        input_size=dlinear_config.get('input_size', 168),
        horizon=dlinear_config.get('horizon', 24),
        max_steps=dlinear_config.get('max_steps', 500)
    )
    
    print("\n开始训练...")
    linear.train(df)
    
    # 测试预测
    print("\n测试预测...")
    result = linear.predict(df)
    
    print(f"\n预测结果:")
    print(f"  方向: {result['direction']}")
    print(f"  置信度: {result['confidence']:.2%}")
    print(f"  预测涨跌: {result['change_pct']:.2f}%")
    
    # 保存模型
    save_path = Path("./models/linear_ensemble")
    save_path.mkdir(parents=True, exist_ok=True)
    linear.save(str(save_path))
    print(f"\n模型已保存到: {save_path}")
    
    return linear


def run_server(config: dict):
    """启动 Web 服务"""
    print("=" * 50)
    print("    Kronos BTC 终极预测系统 - Web 服务")
    print("=" * 50)
    
    webui_config = config.get('webui', {})
    host = webui_config.get('host', '127.0.0.1')
    port = webui_config.get('port', 5000)
    
    print(f"\n启动服务: http://{host}:{port}")
    
    # 检查是否有 webui 模块
    webui_path = Path(__file__).parent / "webui" / "app.py"
    if webui_path.exists():
        sys.path.insert(0, str(Path(__file__).parent / "webui"))
        from app import app
        app.run(host=host, port=port, debug=webui_config.get('debug', False))
    else:
        print("WebUI 模块未找到")


def run_report(config: dict):
    """生成分析报告"""
    from data import BTCDataManager, DataProcessor
    from indicators import TechnicalAnalyzer
    from sentiment import FearGreedIndex, ExchangeFlowTracker
    
    print("=" * 50)
    print("    Kronos BTC 终极预测系统 - 分析报告")
    print("=" * 50)
    
    # 加载数据
    data_config = config.get('data', {})
    manager = BTCDataManager(cache_dir=data_config.get('cache_dir', './data/cache'))
    processor = DataProcessor()
    
    df = manager.get_data('1h')
    if df.empty:
        print("错误: 无数据")
        return
    
    df = processor.process(df)
    
    # 基本信息
    print(f"\n时间范围: {df['timestamps'].iloc[0]} ~ {df['timestamps'].iloc[-1]}")
    print(f"数据量: {len(df)} 条")
    print(f"当前价格: ${df['close'].iloc[-1]:,.2f}")
    
    # 技术分析
    print("\n--- 技术分析 ---")
    tech = TechnicalAnalyzer()
    analysis = tech.analyze(df)
    
    print(f"技术得分: {analysis['tech_score']}")
    print(f"RSI(14): {analysis['indicators']['rsi']:.1f}")
    print(f"MACD 柱: {analysis['indicators']['macd']:.2f}")
    print(f"布林位置: {analysis['indicators']['bb_position']:.2f}")
    
    # 情绪分析
    print("\n--- 情绪分析 ---")
    fg = FearGreedIndex()
    fg_data = fg.get_current()
    print(f"恐惧贪婪指数: {fg_data['value']} ({fg_data['classification']})")
    print(f"信号: {fg_data['signal']}")
    
    # 链上数据
    print("\n--- 链上数据 ---")
    ef = ExchangeFlowTracker()
    ef_data = ef.get_netflow()
    print(f"净流入: {ef_data['netflow_btc']:.0f} BTC")
    print(f"信号: {ef_data['signal']}")
    
    # 总结
    print("\n--- 综合建议 ---")
    if analysis['tech_score'] > 30 and fg_data['score'] > 0:
        print("综合看涨，建议逢低做多")
    elif analysis['tech_score'] < -30 and fg_data['score'] < 0:
        print("综合看跌，建议逢高做空")
    else:
        print("信号混合，建议观望")
    
    print("\n" + "=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description="Kronos BTC 终极预测系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
模式说明:
  predict       - 生成预测信号
  backtest      - 完整回测分析
  download      - 下载/更新数据
  train-linear  - 训练 DLinear/NLinear 模型
  server        - 启动 Web 服务
  report        - 生成分析报告
"""
    )
    
    parser.add_argument(
        '--mode', '-m',
        choices=['predict', 'backtest', 'download', 'train-linear', 'server', 'report'],
        default='predict',
        help='运行模式'
    )
    
    parser.add_argument(
        '--config', '-c',
        default=None,
        help='配置文件路径'
    )
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 设置日志
    log_config = config.get('logging', {})
    setup_logging(
        level=log_config.get('level', 'INFO'),
        log_file=log_config.get('file')
    )
    
    # 运行对应模式
    mode_funcs = {
        'predict': run_predict,
        'backtest': run_backtest,
        'download': run_download,
        'train-linear': run_train_linear,
        'server': run_server,
        'report': run_report
    }
    
    func = mode_funcs.get(args.mode)
    if func:
        func(config)
    else:
        print(f"未知模式: {args.mode}")


if __name__ == '__main__':
    main()
