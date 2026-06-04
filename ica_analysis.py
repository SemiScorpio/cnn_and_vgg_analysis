"""
ICS & Training-Integrated Landscape Analysis
=============================================
严格遵循论文 "How Does Batch Normalization Help Optimization?" (NeurIPS 2018)

实现两部分:
  1. Section 2 / Definition 2.1: 内部协变量偏移 (ICS) 测量
  2. Section 3.2: 训练过程中的 Loss Landscape 指标记录
     (Figure 4 风格, 横轴 = training steps)

论文核心假设: BN 不减少 ICS，但显著改善 landscape 平滑度。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys
import copy
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.vgg import VGG_A, VGG_A_BatchNorm
from data.loaders import get_cifar_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

home_path = os.path.dirname(os.path.abspath(__file__))
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')
os.makedirs(figures_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)


# ============================================================
# Definition 2.1: Internal Covariate Shift (ICS)
# ============================================================
#
# 对于每一层 i，在时间步 t:
#   G_t,i   = ∇_{W_i} L(W_1,...,W_k)     ← 所有层当前参数
#   G'_t,i  = ∇_{W_i} L(W'_1,...,W'_{i-1}, W_i,...,W_k)  ← 前 i-1 层已更新
#
# ICS = ||G_t,i - G'_t,i||₂
# 同时测量 cosine similarity (1 = 完全一致, -1 = 反向)

def measure_ics(model, dataloader, criterion, optimizer):
    """
    对当前模型状态测量 ICS (Definition 2.1)。

    对每个线性层:
      1. 计算当前梯度 G
      2. 对前面所有层做一步 SGD 更新
      3. 重新计算梯度 G'
      4. 记录 ||G - G'|| 和 cosine similarity

    Args:
        model: 当前模型 (已经过若干步训练)
        dataloader: DataLoader
        criterion: loss function
        optimizer: 当前优化器

    Returns:
        ics_l2: {layer_name: L2 diff}
        ics_cos: {layer_name: cosine similarity}
        layer_names: list of str
    """
    model.train()
    model.to(device)

    # 获取一个 batch
    x, y = next(iter(dataloader))
    x, y = x.to(device), y.to(device)

    # 保存当前所有参数
    current_params = OrderedDict(
        (name, p.clone().detach())
        for name, p in model.named_parameters()
    )

    # 找到所有 Linear/Conv 层（有权重的层）
    trainable_layers = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)) and module.weight.requires_grad:
            trainable_layers.append(name)

    # Step 1: 计算所有层的当前梯度 G
    model.zero_grad()
    output = model(x)
    loss = criterion(output, y)
    loss.backward()

    grads_G = OrderedDict()
    for name, p in model.named_parameters():
        if p.grad is not None:
            grads_G[name] = p.grad.clone().detach()

    # Step 2 & 3: 逐层测量 — 更新前面层，重新计算后面层梯度
    ics_l2 = OrderedDict()
    ics_cos = OrderedDict()

    # 对每个 trainable 层组（按 forward 顺序）
    layer_names_sorted = sorted(
        [(name, sum(1 for n in trainable_layers if n in name or name in n
                    or trainable_layers.index(n) < trainable_layers.index(name)))
         for name in trainable_layers],
        key=lambda x: x[1]
    )
    layer_names_sorted = [n for n, _ in layer_names_sorted]

    for i, layer_name in enumerate(trainable_layers):
        # 重置模型到当前状态
        for name, p in model.named_parameters():
            if name in current_params:
                p.data.copy_(current_params[name])

        # 获取该层的所有参数名
        layer_param_names = [
            name for name, module in model.named_parameters()
            if name.startswith(layer_name + '.') or name == layer_name
        ]
        if not layer_param_names:
            # 尝试匹配: layer_name 是 module path
            layer_param_names = [
                name for name, _ in model.named_parameters()
                if name.startswith(layer_name.rsplit('.', 1)[0] + '.')
            ]
            if not layer_param_names:
                continue

        # 对该层之前的所有层做一步 SGD 更新
        prev_layer_param_names = []
        for prev_name in trainable_layers[:i]:
            prev_params = [
                n for n, _ in model.named_parameters()
                if n.startswith(prev_name + '.')
            ]
            prev_layer_param_names.extend(prev_params)

        if prev_layer_param_names:
            # 对前面层的参数做一次小步更新（模拟 training step）
            lr = optimizer.param_groups[0]['lr']
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in prev_layer_param_names and name in grads_G:
                        # 取梯度的方向，步长 = lr (模拟一次 SGD)
                        p.data -= lr * grads_G[name]

        # 重新计算该层的梯度 G'
        model.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()

        # 测量 ||G - G'|| 和 cosine
        l2_total = 0.0
        cos_total = 0.0
        count = 0
        for name in layer_param_names:
            if name in grads_G and p.grad is not None:
                g = grads_G[name].flatten()
                gp = model.get_parameter(name).grad.flatten()
                l2_total += (gp - g).norm().item() ** 2
                cos_total += torch.nn.functional.cosine_similarity(
                    g.unsqueeze(0), gp.unsqueeze(0)).item()
                count += 1

        if count > 0:
            ics_l2[layer_name] = np.sqrt(l2_total)
            ics_cos[layer_name] = cos_total / count

    # 恢复模型
    for name, p in model.named_parameters():
        if name in current_params:
            p.data.copy_(current_params[name])

    return ics_l2, ics_cos, trainable_layers


# ============================================================
# Section 3.2: 训练过程中的 Landscape 测量
# ============================================================
#
# 论文 Appendix A.2.2:
#   VGG: α ∈ [1/2, 4] × learning_rate, 最大步长 = 学习率发散前的 0.4 倍
#   在每个 training step 做这个小测量

def measure_landscape_at_step(model, dataloader, criterion, lr):
    """
    在当前 training step 测量 landscape 指标 (Figure 4 风格)。

    沿梯度方向走不同 α 步长，记录:
      - loss 的 max/min (loss landscape 带状图)
      - 梯度 ℓ₂ 变化 (gradient predictiveness)
      - 最大梯度差异比率 (β-smoothness)

    Args:
        model: 当前模型
        dataloader: DataLoader (同一个 batch)
        criterion: loss
        lr: 当前学习率

    Returns:
        landscape_metrics: dict
    """
    model.train()
    model.to(device)

    x, y = next(iter(dataloader))
    x, y = x.to(device), y.to(device)

    initial_params = [p.clone().detach() for p in model.parameters()]

    # 计算当前梯度 g = ∇L(θ)
    model.zero_grad()
    output = model(x)
    loss_0 = criterion(output, y).item()
    loss = criterion(output, y)
    loss.backward()
    grads = [p.grad.clone().detach() for p in model.parameters()]

    # 步长范围: 论文 VGG = [1/2, 4] × lr
    alphas = np.array([0.5, 1.0, 2.0, 4.0]) * lr

    # 沿负梯度方向: θ - α·g
    neg_grads = [-g if g is not None else None for g in grads]

    losses = [loss_0]
    grad_diffs = [0.0]
    grad_diff_ratios = [0.0]

    prev_grad_norm = None

    for alpha in alphas:
        with torch.no_grad():
            for p, d, p0 in zip(model.parameters(), neg_grads, initial_params):
                if d is not None:
                    p.copy_(p0 + alpha * d)  # θ - α·g

        # Loss
        with torch.no_grad():
            l_alpha = criterion(model(x), y).item()
        losses.append(l_alpha)

        # Gradient at perturbed point
        model.zero_grad()
        output = model(x)
        loss_alpha = criterion(output, y)
        loss_alpha.backward()
        new_grads = [p.grad.clone().detach() for p in model.parameters()]

        diff_sq = 0.0
        for g0, g1 in zip(grads, new_grads):
            if g0 is not None and g1 is not None:
                diff_sq += (g1 - g0).norm().item() ** 2
        diff = np.sqrt(diff_sq)
        grad_diffs.append(diff)

        # β = diff / ||α·g|| ≈ diff / (α * ||g||)
        if prev_grad_norm is None:
            prev_grad_norm = np.sqrt(
                sum(g.norm().item() ** 2 for g in grads if g is not None))
        effective_dist = alpha * prev_grad_norm
        grad_diff_ratios.append(diff / max(effective_dist, 1e-10))

        # 恢复
        with torch.no_grad():
            for p, p0 in zip(model.parameters(), initial_params):
                p.copy_(p0)

    return {
        'loss_max': max(losses),
        'loss_min': min(losses),
        'loss_0': loss_0,
        'grad_diff_2x_lr': grad_diffs[2],       # α = 2×lr 时的梯度差异
        'grad_diff_4x_lr': grad_diffs[3],       # α = 4×lr 时的梯度差异
        'max_beta': max(grad_diff_ratios),      # 最大 β-smoothness
        'mean_beta': np.mean(grad_diff_ratios[1:]),
        'losses': losses,
        'grad_diffs': grad_diffs,
        'alphas': [0.0] + alphas.tolist(),
    }


# ============================================================
# 训练 + 周期性测量
# ============================================================

def train_with_measurements(model_class, model_name, train_loader, val_loader,
                            device, lr=0.001, epochs=30,
                            measure_interval=3):
    """
    训练模型，定期测量 ICS 和 landscape 指标。

    论文风格: 横轴 = training steps, 每 measure_interval 步测量一次。
    """
    model = model_class().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # 记录
    history = {
        'steps': [],
        'train_loss': [],
        'val_acc': [],
        # ICS
        'ics_l2': [],        # 各层 ICS L2 的均值
        'ics_cos': [],       # 各层 cosine 的均值
        # Landscape
        'loss_range': [],    # max - min loss along gradient
        'grad_diff_4x': [],  # 4×lr 处的梯度差异
        'max_beta': [],      # 最大 β-smoothness
    }

    batches_per_epoch = len(train_loader)
    step = 0

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

            # 定期测量
            if step % measure_interval == 0:
                # ICS
                ics_l2, ics_cos, layers = measure_ics(
                    model, train_loader, criterion, optimizer)

                # Landscape
                landscape = measure_landscape_at_step(
                    model, train_loader, criterion, lr)

                # 记录
                history['steps'].append(step)
                history['train_loss'].append(loss.item())
                history['ics_l2'].append(
                    np.mean(list(ics_l2.values())) if ics_l2 else 0.0)
                history['ics_cos'].append(
                    np.mean(list(ics_cos.values())) if ics_cos else 0.0)
                history['loss_range'].append(
                    landscape['loss_max'] - landscape['loss_min'])
                history['grad_diff_4x'].append(
                    landscape['grad_diff_4x_lr'])
                history['max_beta'].append(
                    landscape['max_beta'])

            step += 1

        # Epoch 结束: 评估
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                outputs = model(x)
                _, pred = outputs.max(1)
                correct += pred.eq(y).sum().item()
                total += y.size(0)
        val_acc = 100.0 * correct / total
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch+1:3d}/{epochs} | Step {step:5d} | "
              f"Loss: {loss.item():.4f} | Val Acc: {val_acc:.2f}% | "
              f"Loss Range: {history['loss_range'][-1]:.4f} | "
              f"ICS L2: {history['ics_l2'][-1]:.4f}")

    return history, model


# ============================================================
# 可视化
# ============================================================

def plot_ics_comparison(history_no_bn, history_with_bn, save_path=None):
    """ICS 对比: Figure 2/3 风格"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # L2
    ax = axes[0]
    ax.plot(history_no_bn['steps'], history_no_bn['ics_l2'],
            color='red', label='VGG-A (no BN)', linewidth=1)
    ax.plot(history_with_bn['steps'], history_with_bn['ics_l2'],
            color='blue', label='VGG-A + BN', linewidth=1)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('ICS (L2 difference)')
    ax.set_title('Internal Covariate Shift (Def 2.1)\n'
                 '||G - G\'|| — lower = less shift')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Cosine
    ax = axes[1]
    ax.plot(history_no_bn['steps'], history_no_bn['ics_cos'],
            color='red', label='VGG-A (no BN)', linewidth=1)
    ax.plot(history_with_bn['steps'], history_with_bn['ics_cos'],
            color='blue', label='VGG-A + BN', linewidth=1)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Cosine Similarity')
    ax.set_title('Gradient Cosine Similarity\n'
                 '(1 = perfect correlation, BN may be LOWER)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle('ICS Analysis: With vs Without BatchNorm',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"ICS comparison saved to {save_path}")
    plt.close()


def plot_landscape_during_training(history_no_bn, history_with_bn, save_path=None):
    """Figure 4 风格: 训练过程中的 landscape 指标"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss Range (Figure 4a)
    ax = axes[0]
    ax.plot(history_no_bn['steps'], history_no_bn['loss_range'],
            color='red', linewidth=1, label='VGG-A (no BN)')
    ax.plot(history_with_bn['steps'], history_with_bn['loss_range'],
            color='blue', linewidth=1, label='VGG-A + BN')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss Range (max - min)')
    ax.set_title('Loss Landscape Variation (Fig 4a)\n(lower = smoother loss)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Gradient Predictiveness (Figure 4b)
    ax = axes[1]
    ax.plot(history_no_bn['steps'], history_no_bn['grad_diff_4x'],
            color='red', linewidth=1, label='VGG-A (no BN)')
    ax.plot(history_with_bn['steps'], history_with_bn['grad_diff_4x'],
            color='blue', linewidth=1, label='VGG-A + BN')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('||∇L(θ-4lr·g) - ∇L(θ)||')
    ax.set_title('Gradient Predictiveness (Fig 4b)\n(lower = more predictive)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # β-smoothness (Figure 4c)
    ax = axes[2]
    ax.plot(history_no_bn['steps'], history_no_bn['max_beta'],
            color='red', linewidth=1, label='VGG-A (no BN)')
    ax.plot(history_with_bn['steps'], history_with_bn['max_beta'],
            color='blue', linewidth=1, label='VGG-A + BN')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Effective β-smoothness')
    ax.set_title('β-smoothness (Fig 4c)\n(lower = better Lipschitz)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Optimization Landscape During Training (cf. Figure 4)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Landscape training plot saved to {save_path}")
    plt.close()


def plot_training_curves(history_no_bn, history_with_bn, save_path=None):
    """补充: 训练曲线 (loss + accuracy)"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history_no_bn['steps'], history_no_bn['train_loss'],
                 color='red', linewidth=1, alpha=0.7, label='VGG-A (no BN)')
    axes[0].plot(history_with_bn['steps'], history_with_bn['train_loss'],
                 color='blue', linewidth=1, alpha=0.7, label='VGG-A + BN')
    axes[0].set_xlabel('Training Step')
    axes[0].set_ylabel('Training Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history_no_bn['val_acc'],
                 'o-', color='red', linewidth=1.5, markersize=4,
                 label='VGG-A (no BN)')
    axes[1].plot(history_with_bn['val_acc'],
                 'o-', color='blue', linewidth=1.5, markersize=4,
                 label='VGG-A + BN')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Validation Accuracy (%)')
    axes[1].set_title('Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Training Performance', fontsize=13, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    plt.close()


# ============================================================
# 主流程
# ============================================================

if __name__ == '__main__':
    print("Loading CIFAR-10 data...")
    # 用小数据集加速 ICS 测量
    train_loader = get_cifar_loader(train=True, batch_size=128, num_workers=4)
    val_loader = get_cifar_loader(train=False, batch_size=128, num_workers=4)

    epochs = 20
    measure_interval = 5  # 每 5 步测量一次 (论文每步都测, 这里为了速度)

    # ---- 训练 VGG-A (无 BN) + 测量 ----
    print("\n" + "="*60)
    print("Training VGG-A (without BN) with ICS + Landscape measurements")
    print("="*60)
    history_no_bn, model_no_bn = train_with_measurements(
        VGG_A, 'VGG_A_noBN', train_loader, val_loader, device,
        lr=0.001, epochs=epochs, measure_interval=measure_interval)

    # ---- 训练 VGG-A + BN + 测量 ----
    print("\n" + "="*60)
    print("Training VGG-A + BatchNorm with ICS + Landscape measurements")
    print("="*60)
    history_with_bn, model_with_bn = train_with_measurements(
        VGG_A_BatchNorm, 'VGG_A_BN', train_loader, val_loader, device,
        lr=0.001, epochs=epochs, measure_interval=measure_interval)

    # ---- 可视化 ----
    plot_training_curves(
        history_no_bn, history_with_bn,
        save_path=os.path.join(figures_path, 'training_curves.png'))

    plot_ics_comparison(
        history_no_bn, history_with_bn,
        save_path=os.path.join(figures_path, 'ics_comparison.png'))

    plot_landscape_during_training(
        history_no_bn, history_with_bn,
        save_path=os.path.join(figures_path, 'landscape_during_training.png'))

    # ---- JSON ----
    import json as _json

    def make_serializable(h):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else
                    [float(x) if isinstance(x, (np.floating, np.integer)) else x
                     for x in v] if isinstance(v, list) else v)
                for k, v in h.items()}

    summary = {
        'no_bn': make_serializable(history_no_bn),
        'with_bn': make_serializable(history_with_bn),
        'config': {
            'epochs': epochs,
            'measure_interval': measure_interval,
            'lr': 0.001,
        },
        'key_findings': {
            'ics': 'If BN has similar or larger ICS but better performance, '
                    'it supports the paper claim that ICS is not the cause of BN success.',
            'loss_range': 'BN should show narrower loss range (smoother loss landscape).',
            'grad_diff': 'BN should show smaller gradient changes (more predictive).',
            'beta': 'BN should show lower β (better Lipschitz constant).',
        }
    }

    json_path = os.path.join(figures_path, 'ics_landscape_summary.json')
    with open(json_path, 'w') as f:
        _json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print("ICS + Landscape Training Analysis COMPLETE")
    print(f"Figures: {figures_path}/")
    print(f"  training_curves.png")
    print(f"  ics_comparison.png")
    print(f"  landscape_during_training.png")
    print(f"JSON: {json_path}")
    print(f"{'='*60}")
