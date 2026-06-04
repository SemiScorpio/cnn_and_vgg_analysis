"""
Task 2: VGG-A Batch Normalization — Loss Landscape Analysis
============================================================
完成 2.1 (VGG-A ± BN 对比) 和 2.2.1 (Loss Landscape) 的实验与可视化。

基于课程提供的骨架代码，补齐所有缺失功能。
"""

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys
import random
from tqdm import tqdm

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.vgg import VGG_A, VGG_A_BatchNorm
from data.loaders import get_cifar_loader

# ============================================================
# 配置
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

num_workers = 4
batch_size = 128

# 路径设置
home_path = os.path.dirname(os.path.abspath(__file__))
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')
os.makedirs(figures_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)


# ============================================================
# 工具函数
# ============================================================

def set_random_seeds(seed_value=0, device='cpu'):
    """设置随机种子确保可复现性"""
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu':
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_accuracy(model, dataloader):
    """计算模型分类准确率"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            _, predicted = outputs.max(1)
            correct += predicted.eq(y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


# ============================================================
# 训练函数（完整版，支持 loss 和 gradient 记录）
# ============================================================

def train(model, optimizer, criterion, train_loader, val_loader,
          scheduler=None, epochs_n=100, best_model_path=None):
    """
    完整训练流程。

    记录:
    - learning_curve: 每个 epoch 的平均 loss
    - train_accuracy_curve / val_accuracy_curve: acc 变化
    - losses_list: 每个 step 的 loss 值 (用于 loss landscape 2.2.1)
    - grads: 每个 step 的梯度范数
    """
    model.to(device)
    learning_curve = [0.0] * epochs_n
    train_accuracy_curve = [0.0] * epochs_n
    val_accuracy_curve = [0.0] * epochs_n
    max_val_accuracy = 0.0
    max_val_accuracy_epoch = 0

    batches_n = len(train_loader)
    losses_list = []  # 记录每个 step 的 loss 值
    grads = []        # 记录每个 step 的梯度 L2 范数

    for epoch in tqdm(range(epochs_n), unit='epoch', desc='Training'):
        if scheduler is not None:
            scheduler.step()

        model.train()
        epoch_loss = 0.0
        epoch_loss_list = []
        epoch_grad_list = []

        for batch_idx, data in enumerate(train_loader):
            x, y = data
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)

            loss.backward()

            # 记录梯度 L2 范数
            total_grad_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_grad_norm += p.grad.data.norm(2).item() ** 2
            total_grad_norm = total_grad_norm ** 0.5
            epoch_grad_list.append(total_grad_norm)

            optimizer.step()

            # 记录 loss
            epoch_loss_list.append(loss.item())
            epoch_loss += loss.item()

        # 记录每个 step 的 loss 和 grad
        losses_list.append(epoch_loss_list)
        grads.append(epoch_grad_list)

        # 计算 epoch 平均 loss
        learning_curve[epoch] = epoch_loss / batches_n

        # 评估
        train_acc = get_accuracy(model, train_loader)
        val_acc = get_accuracy(model, val_loader)
        train_accuracy_curve[epoch] = train_acc
        val_accuracy_curve[epoch] = val_acc

        # 保存最佳模型
        if val_acc > max_val_accuracy:
            max_val_accuracy = val_acc
            max_val_accuracy_epoch = epoch
            if best_model_path:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'val_acc': val_acc,
                }, best_model_path)

        # 绘制实时曲线
        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1:3d}/{epochs_n} | '
                  f'Train Loss: {learning_curve[epoch]:.4f} | '
                  f'Train Acc: {train_acc:.2f}% | '
                  f'Val Acc: {val_acc:.2f}%')

    print(f'\nBest Val Acc: {max_val_accuracy:.2f}% at epoch {max_val_accuracy_epoch}')

    return {
        'learning_curve': learning_curve,
        'train_accuracy_curve': train_accuracy_curve,
        'val_accuracy_curve': val_accuracy_curve,
        'losses_list': losses_list,
        'grads': grads,
        'best_acc': max_val_accuracy,
        'best_epoch': max_val_accuracy_epoch,
    }


# ============================================================
# Loss Landscape 实验
# ============================================================

def run_loss_landscape_experiment(model_class, model_name, lr_list,
                                   train_loader, val_loader, epochs_n=30):
    """
    对给定模型和多个学习率训练，收集 loss 数据用于 landscape 可视化。

    满足 2.2.1 的要求：
    - 多个 lr 训练同一架构
    - 收集每个 step 的 loss
    - 构建 max_curve / min_curve
    """
    print(f"\n{'='*60}")
    print(f"Loss Landscape: {model_name}")
    print(f"Learning rates: {lr_list}")
    print(f"{'='*60}")

    model_path = os.path.join(models_path, f'{model_name}_landscape')
    os.makedirs(model_path, exist_ok=True)

    all_results = {}

    for lr in lr_list:
        print(f"\n--- Training {model_name} with lr={lr} ---")
        set_random_seeds(seed_value=2020, device=str(device))

        model = model_class()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        best_model_file = os.path.join(model_path, f'lr_{lr}_best.pth')
        result = train(model, optimizer, criterion, train_loader, val_loader,
                       epochs_n=epochs_n, best_model_path=best_model_file)

        all_results[f'lr={lr}'] = result
        print(f"  lr={lr}: Best Val Acc = {result['best_acc']:.2f}%")

    # 构建 max_curve / min_curve
    # 对齐到相同长度
    min_steps = min(
        len(res['losses_list']) for res in all_results.values()
    )
    min_inner = min(
        len(res['losses_list'][0]) if res['losses_list'] else 0
        for res in all_results.values()
    )

    # 按 step 汇总（取同一 batch idx 的 loss）
    # 用 epoch loss 作为替代方案（更稳定）
    all_learning_curves = np.array([
        res['learning_curve'][:min_steps]
        for res in all_results.values()
    ])

    max_curve = np.max(all_learning_curves, axis=0)
    min_curve = np.min(all_learning_curves, axis=0)

    return {
        'all_results': all_results,
        'max_curve': max_curve,
        'min_curve': min_curve,
        'lr_list': lr_list,
        'model_name': model_name,
    }


def plot_loss_landscape(result_without_bn, result_with_bn, save_path=None):
    """
    将 VGG-A ± BN 的 loss landscape 画在同一张图上。

    满足 2.2.1 要求：fill_between 填充区域。
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, (result, title) in zip(
        axes,
        [(result_without_bn, 'VGG-A (without BN)'),
         (result_with_bn, 'VGG-A + BatchNorm')]
    ):
        epochs = range(1, len(result['max_curve']) + 1)

        # fill_between
        ax.fill_between(epochs, result['min_curve'], result['max_curve'],
                        alpha=0.3, color='blue', label='Loss variation range')

        # 单独画每条 lr 的曲线
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(result['lr_list'])))
        for lr_str, color in zip(result['all_results'].keys(), colors):
            curve = result['all_results'][lr_str]['learning_curve'][:len(epochs)]
            ax.plot(epochs, curve, color=color, linewidth=1.0, alpha=0.7,
                    label=lr_str)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Training Loss')
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Loss Landscape: VGG-A with vs without Batch Normalization',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Loss landscape saved to {save_path}")
    plt.close()


def plot_training_comparison(result_no_bn, result_with_bn, save_path=None):
    """对比 VGG-A ± BN 的训练曲线（acc 和 loss）"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 取最佳 lr 的结果
    best_no_bn = max(result_no_bn['all_results'].values(),
                     key=lambda r: r['best_acc'])
    best_with_bn = max(result_with_bn['all_results'].values(),
                       key=lambda r: r['best_acc'])

    epochs = range(1, len(best_no_bn['val_accuracy_curve']) + 1)

    # Accuracy
    axes[0].plot(epochs, best_no_bn['val_accuracy_curve'][:len(epochs)],
                 label='VGG-A (no BN)', linewidth=2)
    axes[0].plot(epochs, best_with_bn['val_accuracy_curve'][:len(epochs)],
                 label='VGG-A + BN', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Validation Accuracy (%)')
    axes[0].set_title('Validation Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(epochs, best_no_bn['learning_curve'][:len(epochs)],
                 label='VGG-A (no BN)', linewidth=2)
    axes[1].plot(epochs, best_with_bn['learning_curve'][:len(epochs)],
                 label='VGG-A + BN', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Training Loss')
    axes[1].set_title('Training Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('VGG-A: With vs Without Batch Normalization (Best LR)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training comparison saved to {save_path}")
    plt.close()


# ============================================================
# 主流程
# ============================================================

if __name__ == '__main__':
    print("Loading CIFAR-10 data...")
    train_loader = get_cifar_loader(train=True, batch_size=batch_size,
                                     num_workers=num_workers)
    val_loader = get_cifar_loader(train=False, batch_size=batch_size,
                                   num_workers=num_workers)

    # 验证数据加载
    for X, y in train_loader:
        print(f"Batch shape: {X.shape}, Labels: {y.shape}")
        print(f"Value range: [{X.min():.3f}, {X.max():.3f}]")
        break

    # 可选：减少数据量加速实验
    # train_loader = get_cifar_loader(train=True, batch_size=batch_size,
    #                                 num_workers=num_workers, n_items=5000)

    # ---- 实验参数 ----
    lr_list = [1e-3, 2e-3, 5e-4, 1e-4]
    epochs_for_landscape = 30  # 每轮 epoch 数

    # ---- 2.1: VGG-A 无 BN ----
    print("\n" + "="*60)
    print("TASK 2.1: VGG-A without Batch Normalization")
    print("="*60)

    result_no_bn = run_loss_landscape_experiment(
        VGG_A, 'VGG_A_noBN', lr_list,
        train_loader, val_loader, epochs_n=epochs_for_landscape
    )

    # ---- 2.1: VGG-A + BN ----
    print("\n" + "="*60)
    print("TASK 2.1: VGG-A with Batch Normalization")
    print("="*60)

    result_with_bn = run_loss_landscape_experiment(
        VGG_A_BatchNorm, 'VGG_A_BN', lr_list,
        train_loader, val_loader, epochs_n=epochs_for_landscape
    )

    # ---- 2.2.1: Loss Landscape 对比图 ----
    print("\n" + "="*60)
    print("TASK 2.2.1: Loss Landscape Visualization")
    print("="*60)

    plot_loss_landscape(
        result_no_bn, result_with_bn,
        save_path=os.path.join(figures_path, 'loss_landscape_comparison.png')
    )

    plot_training_comparison(
        result_no_bn, result_with_bn,
        save_path=os.path.join(figures_path, 'training_comparison_bn.png')
    )

    # ---- 数据导出 ----
    np.savez(os.path.join(models_path, 'loss_landscape_data.npz'),
             lr_list=lr_list,
             no_bn_max_curve=result_no_bn['max_curve'],
             no_bn_min_curve=result_no_bn['min_curve'],
             with_bn_max_curve=result_with_bn['max_curve'],
             with_bn_min_curve=result_with_bn['min_curve'],
             )

    # ---- JSON 摘要 ----
    import json as _json

    def _extract_landscape(result):
        """提取 landscape 结果中的关键数值"""
        summary = {'lr_list': result['lr_list']}
        for lr_str, res in result['all_results'].items():
            summary[lr_str] = {
                'best_val_acc': float(res['best_acc']),
                'best_epoch': int(res['best_epoch']),
                'final_train_loss': float(res['learning_curve'][-1]),
            }
        summary['max_curve'] = result['max_curve'].tolist()
        summary['min_curve'] = result['min_curve'].tolist()
        return summary

    landscape_json = {
        'no_bn': _extract_landscape(result_no_bn),
        'with_bn': _extract_landscape(result_with_bn),
        'lr_list': lr_list,
        'epochs': epochs_for_landscape,
    }
    json_path = os.path.join(figures_path, 'loss_landscape_summary.json')
    with open(json_path, 'w') as f:
        _json.dump(landscape_json, f, indent=2)
    print(f"JSON summary saved to: {json_path}")

    print("\n" + "="*60)
    print("TASK 2.1 + 2.2.1 COMPLETE")
    print(f"Figures saved to: {figures_path}")
    print(f"JSON summary: {json_path}")
    print(f"Models saved to: {models_path}")
    print("="*60)
