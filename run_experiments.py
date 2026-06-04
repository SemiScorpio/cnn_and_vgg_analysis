"""
Task 1: Batch Experiment Runner
===============================
系统化运行所有 Task 1 要求实验:
  1.3(a) 不同 neurons/filters
  1.3(b) 不同 loss functions
  1.3(c) 不同 activation functions
  1.4(a) 不同 optimizers
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import sys
import json
from datetime import datetime
from collections import OrderedDict
print("开始导入模块...")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import CIFAR10CNN, get_model_variant, get_num_parameters
from train import set_seed, get_cifar10_loaders, train
print("基础模块导入完成")
from visualize import (plot_training_curves, plot_model_comparison,
                       plot_loss_variation)
print("可视化模块导入完成")


# ============================================================
# 实验定义
# ============================================================

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def run_all_experiments(device=None, save_dir='./results/task1', quick_mode=False,
                        run_name=None):
    """
    运行 Task 1 所有实验。

    Args:
        device: torch device
        save_dir: 结果保存根目录
        quick_mode: True 时用较少 epochs 快速验证
        run_name: 本次运行的名称，None 则自动生成时间戳
    """
    if device is None:
        device = get_device()
    print(f"Using device: {device}")

    # 自动生成 runs 子目录，避免覆盖之前的结果
    if run_name is None:
        run_name = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = os.path.join(save_dir, run_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"Run name: {run_name}")
    print(f"Save dir: {os.path.abspath(save_dir)}")

    epochs = 5 if quick_mode else 200
    batch_size = 128

    results_summary = OrderedDict()

    # 辅助函数: 统一保存一个实验的结果
    def save_experiment_result(exp_name, history, n_params, extra_info=None):
        """保存 best model (由 train 内部完成), history.npy, summary.json"""
        # history.npy
        hist_dict = {
            'train_loss': history['train_loss'],
            'train_acc': history['train_acc'],
            'test_loss': history['test_loss'],
            'test_acc': history['test_acc'],
            'best_acc': history['best_acc'],
            'best_epoch': history['best_epoch'],
        }
        np.save(os.path.join(save_dir, f'{exp_name}_history.npy'), hist_dict)

        # summary.json
        summary = {
            'experiment': exp_name,
            'model_params': n_params,
            'best_test_acc': float(history['best_acc']),
            'best_epoch': int(history['best_epoch']),
            'final_test_acc': float(history['test_acc'][-1]) if history['test_acc'] else None,
            'num_epochs': epochs,
        }
        if extra_info:
            summary.update(extra_info)
        import json as _json
        with open(os.path.join(save_dir, f'{exp_name}_summary.json'), 'w') as f:
            _json.dump(summary, f, indent=2)

        # 更新全局 results_summary
        entry = {'test_acc': history['best_acc'], 'params': n_params,
                 'best_epoch': history['best_epoch']}
        if extra_info:
            entry.update(extra_info)
        results_summary[exp_name] = entry

    # -------------------------------
    # 实验 1: 不同模型变体 (1.3a)
    # -------------------------------
    set_seed(42)
    print("\n" + "="*70)
    print("EXPERIMENT 1: Different Model Architectures (1.3a)")
    print("="*70)

    model_names = ['small', 'base', 'large', 'residual', 'no_bn', 'no_dropout', 'optimized', 'resnet18']
    trainloader, testloader = get_cifar10_loaders(batch_size=batch_size, num_workers=2)

    for model_name in model_names:
        exp_name = f"arch_{model_name}"
        print(f"\n--- Training: {model_name} ---")

        model = get_model_variant(model_name)
        model = model.to(device)
        n_params = get_num_parameters(model)
        criterion = nn.CrossEntropyLoss()

        # 根据模型类型选择最优优化器
        is_resnet = model_name in ('resnet18', 'resnet34')
        if is_resnet:
            optimizer = optim.SGD(model.parameters(), lr=0.05, momentum=0.9,
                                  weight_decay=5e-4, nesterov=True)
        else:
            optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        save_path = os.path.join(save_dir, f'{exp_name}_best.pth')
        history = train(model, trainloader, testloader, optimizer, criterion, device,
                        epochs=epochs, scheduler=scheduler, save_path=save_path,
                        save_best=True, verbose=False)

        save_experiment_result(exp_name, history, n_params,
                               extra_info={'model_name': model_name})
        print(f"  {model_name}: Best Acc={history['best_acc']:.2f}%, Params={n_params:,}")

    # -------------------------------
    # 实验 2: 不同激活函数 (1.3c)
    # -------------------------------
    set_seed(42)
    print("\n" + "="*70)
    print("EXPERIMENT 2: Different Activation Functions (1.3c)")
    print("="*70)

    activations = ['relu', 'leaky_relu', 'elu', 'gelu', 'silu']
    base_config = get_model_variant('base').config

    for act_name in activations:
        exp_name = f"act_{act_name}"
        print(f"\n--- Training: activation={act_name} ---")

        config = base_config.copy()
        config['activation'] = act_name
        model = CIFAR10CNN(config).to(device)
        n_params = get_num_parameters(model)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        save_path = os.path.join(save_dir, f'{exp_name}_best.pth')
        history = train(model, trainloader, testloader, optimizer, criterion, device,
                        epochs=epochs, scheduler=scheduler, save_path=save_path,
                        save_best=True, verbose=False)

        save_experiment_result(exp_name, history, n_params,
                               extra_info={'activation': act_name})
        print(f"  {act_name}: Best Acc={history['best_acc']:.2f}%")

    # -------------------------------
    # 实验 3: 不同优化器 (1.4a)
    # -------------------------------
    set_seed(42)
    print("\n" + "="*70)
    print("EXPERIMENT 3: Different Optimizers (1.4a)")
    print("="*70)

    optimizers_config = {
        'adam': lambda p: optim.Adam(p, lr=0.001, weight_decay=1e-4),
        'adamw': lambda p: optim.AdamW(p, lr=0.001, weight_decay=1e-4),
        'sgd': lambda p: optim.SGD(p, lr=0.05, momentum=0.9, weight_decay=1e-4, nesterov=True),
        'rmsprop': lambda p: optim.RMSprop(p, lr=0.001, weight_decay=1e-4),
    }

    for opt_name, opt_fn in optimizers_config.items():
        exp_name = f"opt_{opt_name}"
        print(f"\n--- Training: optimizer={opt_name} ---")

        model = get_model_variant('base').to(device)
        n_params = get_num_parameters(model)

        criterion = nn.CrossEntropyLoss()
        optimizer = opt_fn(model.parameters())
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        save_path = os.path.join(save_dir, f'{exp_name}_best.pth')
        history = train(model, trainloader, testloader, optimizer, criterion, device,
                        epochs=epochs, scheduler=scheduler, save_path=save_path,
                        save_best=True, verbose=False)

        save_experiment_result(exp_name, history, n_params,
                               extra_info={'optimizer': opt_name})
        print(f"  {opt_name}: Best Acc={history['best_acc']:.2f}%")

    # -------------------------------
    # 实验 4: 不同损失函数 + 正则化 (1.3b)
    # -------------------------------
    set_seed(42)
    print("\n" + "="*70)
    print("EXPERIMENT 4: Different Loss Functions & Regularization (1.3b)")
    print("="*70)

    loss_configs = OrderedDict({
        'ce_base': {'weight_decay': 1e-4, 'label': 'CrossEntropy + WD=1e-4'},
        'ce_high_wd': {'weight_decay': 1e-3, 'label': 'CrossEntropy + WD=1e-3'},
        'ce_low_wd': {'weight_decay': 0, 'label': 'CrossEntropy (no reg)'},
    })

    for exp_key, cfg in loss_configs.items():
        print(f"\n--- Training: {cfg['label']} ---")

        model = get_model_variant('base').to(device)
        n_params = get_num_parameters(model)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=0.001,
                                weight_decay=cfg['weight_decay'])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        save_path = os.path.join(save_dir, f'loss_{exp_key}_best.pth')
        history = train(model, trainloader, testloader, optimizer, criterion, device,
                        epochs=epochs, scheduler=scheduler, save_path=save_path,
                        save_best=True, verbose=False)

        save_experiment_result(f'loss_{exp_key}', history, n_params,
                               extra_info={'weight_decay': cfg['weight_decay'],
                                           'label': cfg['label']})
        print(f"  {cfg['label']}: Best Acc={history['best_acc']:.2f}%")

    # -------------------------------
    # 实验 5: Loss Landscape — 不同学习率 (1.5 + 2.2兼容)
    # -------------------------------
    set_seed(42)
    print("\n" + "="*70)
    print("EXPERIMENT 5: Loss Landscape with Different LRs (1.5 + 2.2)")
    print("="*70)

    lr_list = [0.001, 0.002, 0.0005, 0.0001]
    lr_histories = OrderedDict()

    for lr in lr_list:
        exp_name = f"lr_{lr}"
        print(f"\n--- Training: lr={lr} ---")

        model = get_model_variant('base').to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = None  # 不用 scheduler 以免干扰

        save_path = os.path.join(save_dir, f'{exp_name}_best.pth')
        history = train(model, trainloader, testloader, optimizer, criterion, device,
                        epochs=epochs, scheduler=scheduler, save_path=save_path,
                        save_best=True, verbose=False)

        lr_histories[f'lr={lr}'] = history
        save_experiment_result(exp_name, history, n_params,
                               extra_info={'lr': lr})
        print(f"  lr={lr}: Best Acc={history['best_acc']:.2f}%")

    # -------------------------------
    # 保存汇总结果
    # -------------------------------
    print("\n" + "="*70)
    print("SAVING SUMMARY RESULTS")
    print("="*70)

    # 保存 results_summary.json (已经由 save_experiment_result 填充)
    with open(os.path.join(save_dir, 'results_summary.json'), 'w') as f:
        json.dump({k: {kk: float(vv) if isinstance(vv, (np.floating, np.integer))
                       else vv for kk, vv in v.items()}
                   for k, v in results_summary.items()}, f, indent=2, default=str)

    # 打印排名
    print("\n🏆  Results Ranking:")
    print("-" * 60)
    sorted_results = sorted(results_summary.items(),
                            key=lambda x: x[1].get('test_acc', 0), reverse=True)
    for rank, (name, info) in enumerate(sorted_results, 1):
        acc = info.get('test_acc', 0)
        params = info.get('params', 0)
        print(f"  {rank:2d}. {name:30s} | Acc: {acc:6.2f}% | Params: {params:>10,}")

    # -------------------------------
    # 生成可视化汇总
    # -------------------------------
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)

    viz_dir = os.path.join(save_dir, 'figures')
    os.makedirs(viz_dir, exist_ok=True)

    # 训练曲线对比：不同模型架构
    arch_histories = OrderedDict()
    for model_name in model_names:
        hist_path = os.path.join(save_dir, f'arch_{model_name}_history.npy')
        if os.path.exists(hist_path):
            arch_histories[model_name] = np.load(hist_path, allow_pickle=True).item()
    if arch_histories:
        plot_training_curves(arch_histories,
                             save_path=os.path.join(viz_dir, 'arch_comparison.png'),
                             title='Model Architecture Comparison')

    # 训练曲线对比：不同激活函数
    act_histories = OrderedDict()
    for act_name in activations:
        hist_path = os.path.join(save_dir, f'act_{act_name}_history.npy')
        if os.path.exists(hist_path):
            act_histories[act_name] = np.load(hist_path, allow_pickle=True).item()
    if act_histories:
        plot_training_curves(act_histories,
                             save_path=os.path.join(viz_dir, 'activation_comparison.png'),
                             title='Activation Function Comparison')

    # 训练曲线对比：不同优化器
    opt_histories = OrderedDict()
    for opt_name in optimizers_config:
        hist_path = os.path.join(save_dir, f'opt_{opt_name}_history.npy')
        if os.path.exists(hist_path):
            opt_histories[opt_name] = np.load(hist_path, allow_pickle=True).item()
    if opt_histories:
        plot_training_curves(opt_histories,
                             save_path=os.path.join(viz_dir, 'optimizer_comparison.png'),
                             title='Optimizer Comparison')

    # 模型大小 vs 精度对比图
    model_comparison = OrderedDict()
    for name, info in sorted_results:
        if 'params' in info and 'test_acc' in info:
            model_comparison[name] = {
                'test_acc': info['test_acc'],
                'params': info['params'],
            }
    if model_comparison:
        plot_model_comparison(model_comparison,
                              save_path=os.path.join(viz_dir, 'model_comparison.png'))

    # Loss Landscape 图
    if lr_histories:
        plot_loss_variation(lr_histories,
                            save_path=os.path.join(viz_dir, 'loss_landscape_lr.png'))

    print(f"\nAll visualizations saved to {os.path.abspath(viz_dir)}/")

    # 汇总保存位置
    print(f"\n{'='*60}")
    print(f"ALL EXPERIMENTS COMPLETE")
    print(f"Results directory: {os.path.abspath(save_dir)}/")
    print(f"  ├── results_summary.json   ← 所有实验结果汇总")
    print(f"  ├── *_best.pth             ← 各实验最佳模型权重")
    print(f"  ├── *_history.npy          ← 各实验训练曲线")
    print(f"  ├── *_summary.json         ← 各实验可读摘要")
    print(f"  └── figures/               ← 对比可视化图表")
    print(f"{'='*60}")

    return results_summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', help='Quick mode (5 epochs) for testing')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--save_dir', type=str, default='./results/task1',
                        help='结果保存根目录 (每次运行自动创建时间戳子目录)')
    parser.add_argument('--run_name', type=str, default=None,
                        help='自定义运行名称，留空则自动使用时间戳')
    parser.add_argument('--visualize', action='store_true',
                        help='实验完成后为最佳模型生成 Grad-CAM / t-SNE 等可视化')
    args = parser.parse_args()

    device = get_device() if args.device == 'auto' else torch.device(args.device)
    print(f"Device: {device}")
    print(f"Quick mode: {args.quick}")
    print(f"Save dir: {args.save_dir}")
    print(f"Visualize: {args.visualize}")

    results = run_all_experiments(device=device, save_dir=args.save_dir,
                                   quick_mode=args.quick, run_name=args.run_name)

    if args.visualize:
        # 找到最佳模型为其生成可视化
        viz_dir = os.path.join(args.save_dir, 'figures')
        os.makedirs(viz_dir, exist_ok=True)

        best_exp = max(results.items(), key=lambda x: x[1].get('test_acc', 0))
        best_name, best_info = best_exp
        print(f"\nGenerating visualizations for best model: {best_name} "
              f"(Acc={best_info['test_acc']:.2f}%)")

        model_path = os.path.join(args.save_dir, f'{best_name}_best.pth')
        if os.path.exists(model_path):
            # 根据模型名重建模型
            model_name = best_info.get('model_name', 'base')
            model = get_model_variant(model_name).to(device)
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])

            from visualize import generate_all_visualizations
            _, testloader = get_cifar10_loaders(batch_size=128, num_workers=2,
                                                 use_augmentation=False)
            generate_all_visualizations(model, None, testloader, device,
                                        save_dir=viz_dir)
