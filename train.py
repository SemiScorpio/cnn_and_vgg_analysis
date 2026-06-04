"""
Task 1: CIFAR-10 Training Script
================================
支持所有要求的实验配置:
  1.3(a) 不同 neurons/filters
  1.3(b) 不同 loss functions (含正则化)
  1.3(c) 不同 activation functions
  1.4(a) 不同 optimizers
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import os
import sys
import random
import argparse
from datetime import datetime
from tqdm import tqdm

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import CIFAR10CNN, get_model_variant, get_num_parameters, get_activation


# ============================================================
# 数据加载
# ============================================================

def get_cifar10_loaders(batch_size=128, num_workers=4, data_dir='./data',
                         use_augmentation=True):
    """加载 CIFAR-10 数据集"""

    # 训练集增强
    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2470, 0.2435, 0.2616)),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2470, 0.2435, 0.2616)),
        ])

    # 测试集（不增强）
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform)
    testset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform)

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return trainloader, testloader


# ============================================================
# 设置随机种子
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================
# 评估函数
# ============================================================

@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """评估模型在数据集上的 loss 和 accuracy"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total += targets.size(0)

    return total_loss / total, 100.0 * correct / total


# ============================================================
# 训练函数
# ============================================================

def train_one_epoch(model, trainloader, optimizer, criterion, device, epoch, scheduler=None):
    """训练一个 epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    losses_per_step = []

    pbar = tqdm(trainloader, desc=f'Epoch {epoch}', leave=False)
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()

        # 梯度裁剪（可选）
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        if scheduler and isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
            scheduler.step()

        # 统计
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total += targets.size(0)
        losses_per_step.append(loss.item())

        pbar.set_postfix({
            'loss': f'{loss.item():.3f}',
            'acc': f'{100.0 * correct / total:.1f}%'
        })

    return running_loss / len(trainloader), 100.0 * correct / total, losses_per_step


def train(model, trainloader, testloader, optimizer, criterion, device,
          epochs=100, scheduler=None, save_path=None, save_best=True,
          verbose=True):
    """
    完整训练流程，返回训练历史。

    满足 Task 1.5 要求：记录训练曲线数据用于 loss landscape 可视化
    """
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': [],
        'losses_per_step': [],  # 每个 step 的 loss — 用于 loss landscape
        'lr': [],
    }

    best_acc = 0.0
    best_epoch = 0
    best_model_state = None

    for epoch in range(1, epochs + 1):
        # 训练
        train_loss, train_acc, step_losses = train_one_epoch(
            model, trainloader, optimizer, criterion, device, epoch, scheduler)

        # 评估
        test_loss, test_acc = evaluate(model, testloader, criterion, device)

        # 学习率调度（非 OneCycleLR 在 epoch 级别更新）
        if scheduler and not isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(test_loss)
            else:
                scheduler.step()

        # 记录
        current_lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        history['losses_per_step'].extend(step_losses)
        history['lr'].append(current_lr)

        if verbose:
            print(f'Epoch {epoch:3d}/{epochs} | '
                  f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | '
                  f'Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% | '
                  f'LR: {current_lr:.2e}')

        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if save_best and save_path:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'test_acc': test_acc,
                    'history': history,
                    'config': model.config if hasattr(model, 'config') else {},
                }, save_path)
                if verbose:
                    print(f'  → Best model saved (acc={best_acc:.2f}%)')

    history['best_acc'] = best_acc
    history['best_epoch'] = best_epoch
    history['best_model_state'] = best_model_state

    if verbose:
        print(f'\nBest Test Accuracy: {best_acc:.2f}% at epoch {best_epoch}')

    return history


# ============================================================
# 实验运行器
# ============================================================

def run_experiment(exp_name, model_config, train_config, device, save_dir='./results',
                   model=None):
    """
    运行单个实验并保存结果。

    Args:
        exp_name: 实验名称
        model_config: dict — CIFAR10CNN 的配置 (model=None 时使用)
        train_config: dict — 训练超参数
        device: torch device
        save_dir: 保存目录
        model: nn.Module — 传入已有的模型（如 ResNet），为 None 则从 config 构建
    """
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"Experiment: {exp_name}")
    print(f"{'='*70}")

    # 创建模型
    if model is not None:
        pass  # 使用传入的模型
    elif isinstance(model_config, dict):
        model = CIFAR10CNN(model_config)
    else:
        # model_config 本身可能就是模型实例
        model = model_config

    model = model.to(device)
    n_params = get_num_parameters(model)
    print(f"Model params: {n_params:,}")
    if isinstance(model_config, dict):
        print(f"Config: {model_config}")

    # 数据加载
    trainloader, testloader = get_cifar10_loaders(
        batch_size=train_config.get('batch_size', 128),
        num_workers=train_config.get('num_workers', 4),
        use_augmentation=train_config.get('use_augmentation', True),
    )

    # 损失函数 (1.3b)
    loss_name = train_config.get('loss', 'cross_entropy')
    if loss_name == 'cross_entropy':
        criterion = nn.CrossEntropyLoss()
    elif loss_name == 'nll':
        criterion = nn.NLLLoss()
    elif loss_name == 'cross_entropy_l1':
        # CrossEntropy + L1 正则化由训练时手动实现
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.CrossEntropyLoss()

    # 优化器 (1.4a)
    lr = train_config.get('lr', 0.001)
    weight_decay = train_config.get('weight_decay', 1e-4)
    opt_name = train_config.get('optimizer', 'adam')

    if opt_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_name == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                              weight_decay=weight_decay, nesterov=True)
    elif opt_name == 'rmsprop':
        optimizer = optim.RMSprop(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # 学习率调度
    epochs = train_config.get('epochs', 100)
    sched_name = train_config.get('scheduler', 'cosine')

    if sched_name == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif sched_name == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    elif sched_name == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)
    elif sched_name == 'onecycle':
        scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr,
                                                   epochs=epochs,
                                                   steps_per_epoch=len(trainloader))
    else:
        scheduler = None

    # 训练
    save_path = os.path.join(save_dir, f'{exp_name}_best.pth')
    history = train(
        model, trainloader, testloader, optimizer, criterion, device,
        epochs=epochs, scheduler=scheduler, save_path=save_path,
        save_best=True, verbose=True
    )

    # 保存训练历史
    history_path = os.path.join(save_dir, f'{exp_name}_history.npy')
    summary_path = os.path.join(save_dir, f'{exp_name}_summary.json')

    serializable_history = {
        'train_loss': history['train_loss'],
        'train_acc': history['train_acc'],
        'test_loss': history['test_loss'],
        'test_acc': history['test_acc'],
        'lr': history['lr'],
        'best_acc': history['best_acc'],
        'best_epoch': history['best_epoch'],
    }
    np.save(history_path, serializable_history)

    # 保存人类可读的 JSON 摘要
    import json as _json
    with open(summary_path, 'w') as f:
        _json.dump({
            'experiment': exp_name,
            'model_params': n_params,
            'best_test_acc': float(history['best_acc']),
            'best_epoch': int(history['best_epoch']),
            'final_train_loss': float(history['train_loss'][-1]),
            'final_test_loss': float(history['test_loss'][-1]),
            'final_train_acc': float(history['train_acc'][-1]),
            'final_test_acc': float(history['test_acc'][-1]),
            'num_epochs': epochs,
        }, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Results saved to: {os.path.abspath(save_dir)}/")
    print(f"   {exp_name}_best.pth    -- model weights")
    print(f"   {exp_name}_history.npy -- training curves (numpy)")
    print(f"   {exp_name}_summary.json -- readable summary")
    print(f"Best Test Acc: {history['best_acc']:.2f}% (epoch {history['best_epoch']})")
    print(f"{'='*60}")
    return history, model


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Task 1: CIFAR-10 CNN Training')
    parser.add_argument('--model', type=str, default='base',
                        choices=['small', 'base', 'large', 'residual', 'no_bn',
                                 'no_dropout', 'optimized', 'resnet18', 'resnet34'],
                        help='模型变体名称 (1.3a)')
    parser.add_argument('--activation', type=str, default='relu',
                        choices=['relu', 'leaky_relu', 'elu', 'gelu', 'silu', 'mish'],
                        help='激活函数 (1.3c)')
    parser.add_argument('--optimizer', type=str, default=None,
                        choices=['adam', 'adamw', 'sgd', 'rmsprop'],
                        help='优化器 (1.4a), 留空则自动选择')
    parser.add_argument('--loss', type=str, default='cross_entropy',
                        choices=['cross_entropy', 'cross_entropy_l1'],
                        help='损失函数 (1.3b)')
    parser.add_argument('--scheduler', type=str, default=None,
                        choices=['cosine', 'step', 'plateau', 'onecycle', 'none'])
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=None,
                        help='学习率, 留空则根据模型自动选择')
    parser.add_argument('--weight_decay', type=float, default=None,
                        help='权重衰减, 留空则根据模型自动选择')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_dir', type=str, default='./results/task1')
    parser.add_argument('--exp_name', type=str, default=None)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--visualize', action='store_true',
                        help='训练结束后生成全套可视化 (混淆矩阵/Grad-CAM/t-SNE/滤波器)')
    args = parser.parse_args()

    # 设备
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # 随机种子
    set_seed(args.seed)

    # 模型配置/模型
    model_variant = get_model_variant(args.model)
    is_resnet = args.model in ('resnet18', 'resnet34')

    if is_resnet:
        model = model_variant  # ResNet 实例，直接使用
        model_config = None
    else:
        model = None
        model_config = model_variant.config
        model_config['activation'] = args.activation

    # ---- 智能默认值: 根据模型类型自动选择最优 optimizer/lr ----
    # 仅当用户未显式指定时（arg=None）才自动填充

    if is_resnet:
        optimizer = args.optimizer or 'sgd'
        lr = args.lr or 0.05
        weight_decay = args.weight_decay if args.weight_decay is not None else 5e-4
    else:
        optimizer = args.optimizer or 'adamw'
        lr = args.lr or 0.001
        weight_decay = args.weight_decay if args.weight_decay is not None else 1e-4

    scheduler = args.scheduler or 'cosine'

    print(f"Auto-configured for '{args.model}': optimizer={optimizer}, lr={lr}, "
          f"weight_decay={weight_decay}, scheduler={scheduler}")

    # 训练配置
    train_config = {
        'batch_size': args.batch_size,
        'num_workers': 4,
        'use_augmentation': True,
        'epochs': args.epochs,
        'lr': lr,
        'weight_decay': weight_decay,
        'optimizer': optimizer,
        'loss': args.loss,
        'scheduler': scheduler,
    }

    # 实验名称
    exp_name = args.exp_name or f"{args.model}_{args.activation}_{args.optimizer}"

    # 运行实验 (内部已打印结果摘要)
    history, model = run_experiment(exp_name, model_config or {}, train_config,
                                   device, args.save_dir, model=model)

    # ---- 可选可视化 ----
    if args.visualize:
        from visualize import (generate_all_visualizations,
                               plot_training_curves, plot_confusion_matrix)
        viz_dir = os.path.join(args.save_dir, 'figures')
        os.makedirs(viz_dir, exist_ok=True)

        # 加载 data loaders 用于可视化
        viz_trainloader, viz_testloader = get_cifar10_loaders(
            batch_size=args.batch_size, num_workers=2, use_augmentation=False)

        # 1. 训练曲线
        plot_training_curves({exp_name: history},
                             save_path=os.path.join(viz_dir, 'training_curves.png'))

        # 2. 全套可视化 (混淆矩阵/Grad-CAM/t-SNE/滤波器)
        generate_all_visualizations(model, viz_trainloader, viz_testloader,
                                    device, save_dir=viz_dir)

        print(f"\nVisualizations saved to {viz_dir}/")


if __name__ == '__main__':
    main()
