"""
Task 2.2 & 2.3: Optimization Landscape Analysis (NeurIPS 2018)
===============================================================
严格遵循论文 "How Does Batch Normalization Help Optimization?" (Santurkar et al., 2018)
Section 3.2 的实验设定，测量 BN 对优化 landscape 的三个影响:

  Figure 4a — Loss Landscape (Lipschitzness of loss):
    L(θ - α·g) 随步长 α 的变化 → BN 使 loss 变化范围更窄

  Figure 4b — Gradient Predictiveness:
    ||∇L(θ - α·g) - ∇L(θ)|| 随步长 α 的变化 → BN 使梯度变化更慢

  Figure 4c — "Effective" β-smoothness:
    max ||∇L(θ+δ) - ∇L(θ)|| / ||δ|| → BN 降低梯度的 Lipschitz 常数

关键方法论（与论文一致）:
  1. 沿梯度方向扰动 (而非随机方向) — 才能逼近 Lipschitz 上界
  2. 全局归一化 — 扰动向量总 L2 范数 = 1
  3. model.train() 模式 — BN 用 batch statistics 保持自洽
  4. 多次随机初始化采样 — 报告 mean ± std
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.vgg import VGG_A, VGG_A_BatchNorm
from data.loaders import get_cifar_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

home_path = os.path.dirname(os.path.abspath(__file__))
figures_path = os.path.join(home_path, 'reports', 'figures')
os.makedirs(figures_path, exist_ok=True)


# ============================================================
# Figure 4a: Loss Landscape — L(θ - α·g) vs α
# ============================================================
# 论文原文: "For each given step in the training process, we compute
# the gradient of the loss at that step and measure how the loss changes
# as we move in that direction."
#
# BN 应使 loss 沿梯度方向的变化更平缓、范围更窄。

def measure_loss_landscape(model, dataloader, criterion,
                           alpha_range=None, n_samples=20):
    """
    Figure 4a: 沿梯度方向走不同步长 α，测量 loss 变化。

    Args:
        model: 模型 (随机初始化)
        dataloader: DataLoader
        criterion: loss function
        alpha_range: 步长范围
        n_samples: 采样数

    Returns:
        alphas: 步长列表
        losses: 实际 loss 值
        initial_loss: 初始 loss
    """
    if alpha_range is None:
        alpha_range = np.logspace(-3, 1, n_samples)  # 论文: [1/2, 4] × lr 附近

    model.train()  # BN 用 batch stats → 内部自洽
    model.to(device)

    x, y = next(iter(dataloader))
    x, y = x.to(device), y.to(device)

    initial_params = [p.clone().detach() for p in model.parameters()]

    # 计算初始 loss 和梯度
    model.zero_grad()
    output = model(x)
    loss_0 = criterion(output, y)
    loss_0.backward()

    grads = [p.grad.clone().detach() for p in model.parameters()]
    # 沿负梯度方向: θ - α·g
    neg_grads = [-g if g is not None else None for g in grads]

    losses = []
    for alpha in alpha_range:
        with torch.no_grad():
            for p, d, p0 in zip(model.parameters(), neg_grads, initial_params):
                if d is not None:
                    p.copy_(p0 + alpha * d)  # θ + α·(-g) = θ - α·g

        with torch.no_grad():
            output = model(x)
            losses.append(criterion(output, y).item())

        # 恢复
        with torch.no_grad():
            for p, p0 in zip(model.parameters(), initial_params):
                p.copy_(p0)

    return alpha_range, np.array(losses), loss_0.item()


# ============================================================
# Figure 4b: Gradient Predictiveness — ||∇L(θ-αg) - ∇L(θ)||
# ============================================================
# 论文原文: "We make analogous measurements for the ℓ₂ distance
# between the loss gradient at a given point of the training and
# the gradients corresponding to different points along the
# original gradient direction."
#
# 注意: 论文的 "gradient predictiveness" 指的是梯度沿移动方向
# 的变化量，而非 Taylor 近似误差。梯度变化越小 → 越可预测。

def measure_gradient_predictiveness(model, dataloader, criterion,
                                    alpha_range=None, n_samples=20):
    """
    Figure 4b: 沿梯度方向移动，测量梯度的 ℓ₂ 变化。

    ||∇L(θ - α·g) - ∇L(θ)||  vs  α

    BN 应使梯度变化更小 → 更可预测。
    """
    if alpha_range is None:
        alpha_range = np.logspace(-3, 1, n_samples)

    model.train()
    model.to(device)

    x, y = next(iter(dataloader))
    x, y = x.to(device), y.to(device)

    initial_params = [p.clone().detach() for p in model.parameters()]

    # 初始梯度 g = ∇L(θ)
    model.zero_grad()
    output = model(x)
    loss = criterion(output, y)
    loss.backward()
    initial_grads = [p.grad.clone().detach() for p in model.parameters()]

    # 沿负梯度方向移动
    neg_grads = [-g if g is not None else None for g in initial_grads]

    grad_diffs = []
    for alpha in alpha_range:
        with torch.no_grad():
            for p, d, p0 in zip(model.parameters(), neg_grads, initial_params):
                if d is not None:
                    p.copy_(p0 + alpha * d)  # θ - α·g

        # 在新点计算梯度
        model.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        new_grads = [p.grad.clone().detach() for p in model.parameters()]

        # ||∇L(θ-αg) - ∇L(θ)||
        diff_sq = 0.0
        for g0, g1 in zip(initial_grads, new_grads):
            if g0 is not None and g1 is not None:
                diff_sq += (g1 - g0).norm().item() ** 2
        grad_diffs.append(np.sqrt(diff_sq))

        # 恢复
        with torch.no_grad():
            for p, p0 in zip(model.parameters(), initial_params):
                p.copy_(p0)

    return alpha_range, np.array(grad_diffs)


# ============================================================
# Figure 4c: Effective β-smoothness — max ||∇L(θ+δ)-∇L(θ)|| / ||δ||
# ============================================================
# 论文原文: "We plot the 'effective' β-smoothness throughout training.
# This refers to the maximum difference (in ℓ₂-norm) in gradient over
# distance moved in that direction."
#
# β-smoothness = Lipschitz constant of gradient
# 越小 → landscape 越平滑 → 一阶优化越稳定

def measure_beta_smoothness(model, dataloader, criterion,
                            max_distance=0.5, n_samples=15):
    """
    Figure 4c: 测量梯度的 Lipschitz 常数 (β-smoothness)。

    沿梯度方向移动，计算 max ||∇L(θ+δ) - ∇L(θ)|| / ||δ||。

    Args:
        max_distance: 论文对 VGG 用 ~0.4 × ||gradient||，
                      这里用绝对值以便对比
        n_samples: 采样点数
    """
    model.train()
    model.to(device)

    x, y = next(iter(dataloader))
    x, y = x.to(device), y.to(device)

    initial_params = [p.clone().detach() for p in model.parameters()]

    # 初始梯度 (同时作为扰动方向 — 论文做法)
    model.zero_grad()
    output = model(x)
    loss = criterion(output, y)
    loss.backward()
    initial_grads = [p.grad.clone().detach() for p in model.parameters()]

    # 全局归一化: 确保整个扰动向量总 L2 范数 = 1
    global_norm_sq = sum(g.norm().item() ** 2 for g in initial_grads if g is not None)
    global_norm = global_norm_sq ** 0.5
    if global_norm < 1e-10:
        global_norm = 1.0
    direction = [
        g / global_norm if g is not None else torch.zeros_like(p)
        for p, g in zip(model.parameters(), initial_grads)
    ]

    distances = np.linspace(0, max_distance, n_samples)
    ratios = []   # ||∇L(θ+δ) - ∇L(θ)|| / ||δ||
    raw_diffs = []  # ||∇L(θ+δ) - ∇L(θ)||

    for d in distances:
        if d < 1e-10:
            ratios.append(0.0)
            raw_diffs.append(0.0)
            continue

        with torch.no_grad():
            for p, p0, dir_vec in zip(model.parameters(), initial_params, direction):
                p.copy_(p0 + d * dir_vec)

        model.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        new_grads = [p.grad.clone().detach() for p in model.parameters()]

        diff_sq = 0.0
        for g0, g1 in zip(initial_grads, new_grads):
            if g0 is not None and g1 is not None:
                diff_sq += (g1 - g0).norm().item() ** 2
        diff = np.sqrt(diff_sq)

        raw_diffs.append(diff)
        ratios.append(diff / d)  # β-smoothness: Lipschitz 常数估计

        # 恢复
        with torch.no_grad():
            for p, p0 in zip(model.parameters(), initial_params):
                p.copy_(p0)

    return distances, np.array(raw_diffs), np.array(ratios)


# ============================================================
# Taylor 近似误差 (补充指标，非论文核心但具有分析价值)
# ============================================================

def measure_taylor_error(model, dataloader, criterion,
                         alpha_range=None, n_samples=20):
    """
    补充指标: 一阶 Taylor 近似误差。

    |L(θ - α·g) - [L(θ) - α·||g||²]|

    越小 → 梯度的一阶可预测性越好。
    """
    if alpha_range is None:
        alpha_range = np.logspace(-6, 0, n_samples)

    model.train()
    model.to(device)

    x, y = next(iter(dataloader))
    x, y = x.to(device), y.to(device)

    initial_params = [p.clone().detach() for p in model.parameters()]

    model.zero_grad()
    output = model(x)
    loss_0 = criterion(output, y)
    loss_0.backward()

    grads = [p.grad.clone().detach() for p in model.parameters()]
    grad_norm_sq = sum(g.norm().item() ** 2 for g in grads if g is not None)

    errors = []
    for alpha in alpha_range:
        with torch.no_grad():
            for p, g, p0 in zip(model.parameters(), grads, initial_params):
                if g is not None:
                    p.copy_(p0 - alpha * g)

        with torch.no_grad():
            actual = criterion(model(x), y).item()

        predicted = loss_0.item() - alpha * grad_norm_sq
        errors.append(abs(actual - predicted))

        with torch.no_grad():
            for p, p0 in zip(model.parameters(), initial_params):
                p.copy_(p0)

    return alpha_range, np.array(errors)


# ============================================================
# 可视化
# ============================================================

def plot_loss_landscape(results_no_bn, results_with_bn, save_path=None):
    """Figure 4a 风格: Loss 沿梯度方向的变化"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (results, title, color) in zip(
        axes,
        [(results_no_bn, 'VGG-A (without BN)', 'red'),
         (results_with_bn, 'VGG-A + BatchNorm', 'blue')]
    ):
        alphas, losses, loss_0 = results[0]  # 第一个 trial
        ax.plot(alphas, losses, 'o-', color=color, label='Loss L(θ-αg)', markersize=3)
        ax.axhline(y=loss_0, color='gray', linestyle='--', alpha=0.5, label=f'L(θ)={loss_0:.3f}')
        ax.set_xscale('log')
        ax.set_xlabel('Step size α')
        ax.set_ylabel('Loss')
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Loss Landscape (Figure 4a): Loss along gradient direction',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Loss landscape saved to {save_path}")
    plt.close()


def plot_gradient_predictiveness(results_no_bn, results_with_bn, save_path=None):
    """Figure 4b 风格: 梯度随移动距离的变化"""
    fig, ax = plt.subplots(figsize=(10, 6))

    def compute_stats(results):
        alphas = results[0][0]
        all_diffs = np.array([r[1] for r in results])
        return alphas, np.mean(all_diffs, axis=0), np.std(all_diffs, axis=0)

    alphas, mean_no, std_no = compute_stats(results_no_bn)
    alphas, mean_bn, std_bn = compute_stats(results_with_bn)

    ax.plot(alphas, mean_no, 'o-', color='red', label='VGG-A (no BN)', markersize=4)
    ax.fill_between(alphas, mean_no - std_no, mean_no + std_no,
                     alpha=0.2, color='red')
    ax.plot(alphas, mean_bn, 'o-', color='blue', label='VGG-A + BN', markersize=4)
    ax.fill_between(alphas, mean_bn - std_bn, mean_bn + std_bn,
                     alpha=0.2, color='blue')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Step size α')
    ax.set_ylabel('||∇L(θ-αg) - ∇L(θ)||')
    ax.set_title('Gradient Predictiveness (Figure 4b):\n'
                 'Gradient change along gradient direction\n'
                 '(lower = more predictive = smoother)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Gradient predictiveness saved to {save_path}")
    plt.close()


def plot_beta_smoothness(results_no_bn, results_with_bn, save_path=None):
    """Figure 4c 风格: β-smoothness (梯度 Lipschitz 常数)"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    def compute_stats(results):
        dists = results[0][0]
        all_diffs = np.array([r[1] for r in results])
        all_ratios = np.array([r[2] for r in results])
        return (dists,
                np.mean(all_diffs, axis=0), np.std(all_diffs, axis=0),
                np.mean(all_ratios, axis=0), np.std(all_ratios, axis=0))

    d_no, md_no, sd_no, mr_no, sr_no = compute_stats(results_no_bn)
    d_bn, md_bn, sd_bn, mr_bn, sr_bn = compute_stats(results_with_bn)

    # 左: 梯度差异 vs 距离
    ax = axes[0]
    ax.plot(d_no, md_no, 'o-', color='red', label='VGG-A (no BN)', markersize=4)
    ax.fill_between(d_no, md_no - sd_no, md_no + sd_no, alpha=0.2, color='red')
    ax.plot(d_bn, md_bn, 'o-', color='blue', label='VGG-A + BN', markersize=4)
    ax.fill_between(d_bn, md_bn - sd_bn, md_bn + sd_bn, alpha=0.2, color='blue')
    ax.set_xlabel('Perturbation distance ||δ||')
    ax.set_ylabel('||∇L(θ+δ) - ∇L(θ)||')
    ax.set_title('Gradient Difference along Gradient Direction')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 右: β = 梯度差异 / 距离
    ax = axes[1]
    ax.plot(d_no[1:], mr_no[1:], 'o-', color='red', label='VGG-A (no BN)', markersize=4)
    ax.fill_between(d_no[1:], mr_no[1:] - sr_no[1:], mr_no[1:] + sr_no[1:],
                     alpha=0.2, color='red')
    ax.plot(d_bn[1:], mr_bn[1:], 'o-', color='blue', label='VGG-A + BN', markersize=4)
    ax.fill_between(d_bn[1:], mr_bn[1:] - sr_bn[1:], mr_bn[1:] + sr_bn[1:],
                     alpha=0.2, color='blue')
    ax.set_xlabel('Perturbation distance ||δ||')
    ax.set_ylabel('β(δ) = ||∇L(θ+δ)-∇L(θ)|| / ||δ||')
    ax.set_title('Effective β-smoothness (Figure 4c)\n(lower = better Lipschitz constant)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle('Gradient Lipschitzness Analysis',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"β-smoothness saved to {save_path}")
    plt.close()


# ============================================================
# 主流程
# ============================================================

if __name__ == '__main__':
    print("Loading CIFAR-10 data...")
    train_loader = get_cifar_loader(train=True, batch_size=128, num_workers=4)
    criterion = nn.CrossEntropyLoss()

    n_trials = 5
    alpha_range = np.logspace(-3, 1, 30)  # 论文: 覆盖 [lr/2, 4*lr] 及更广范围

    # ---- Figure 4a: Loss Landscape ----
    print("\n" + "="*60)
    print("Figure 4a: Loss Landscape along gradient direction")
    print("="*60)

    print("Measuring VGG-A (no BN)...")
    results_no_bn_loss = []
    for i in range(n_trials):
        model = VGG_A().to(device)
        results_no_bn_loss.append(
            measure_loss_landscape(model, train_loader, criterion,
                                   alpha_range=alpha_range, n_samples=30))
    print(f"  {n_trials} trials done")

    print("Measuring VGG-A + BN...")
    results_with_bn_loss = []
    for i in range(n_trials):
        model = VGG_A_BatchNorm().to(device)
        results_with_bn_loss.append(
            measure_loss_landscape(model, train_loader, criterion,
                                   alpha_range=alpha_range, n_samples=30))
    print(f"  {n_trials} trials done")

    plot_loss_landscape(
        results_no_bn_loss, results_with_bn_loss,
        save_path=os.path.join(figures_path, 'fig4a_loss_landscape.png'))

    # ---- Figure 4b: Gradient Predictiveness ----
    print("\n" + "="*60)
    print("Figure 4b: Gradient Predictiveness")
    print("="*60)

    print("Measuring VGG-A (no BN)...")
    results_no_bn_pred = []
    for i in range(n_trials):
        model = VGG_A().to(device)
        results_no_bn_pred.append(
            measure_gradient_predictiveness(model, train_loader, criterion,
                                            alpha_range=alpha_range, n_samples=30))
    print(f"  {n_trials} trials done")

    print("Measuring VGG-A + BN...")
    results_with_bn_pred = []
    for i in range(n_trials):
        model = VGG_A_BatchNorm().to(device)
        results_with_bn_pred.append(
            measure_gradient_predictiveness(model, train_loader, criterion,
                                            alpha_range=alpha_range, n_samples=30))
    print(f"  {n_trials} trials done")

    plot_gradient_predictiveness(
        results_no_bn_pred, results_with_bn_pred,
        save_path=os.path.join(figures_path, 'fig4b_gradient_predictiveness.png'))

    # ---- Figure 4c: β-smoothness ----
    print("\n" + "="*60)
    print("Figure 4c: Effective β-smoothness")
    print("="*60)

    print("Measuring VGG-A (no BN)...")
    results_no_bn_beta = []
    for i in range(n_trials):
        model = VGG_A().to(device)
        results_no_bn_beta.append(
            measure_beta_smoothness(model, train_loader, criterion,
                                    max_distance=0.5, n_samples=15))
    print(f"  {n_trials} trials done")

    print("Measuring VGG-A + BN...")
    results_with_bn_beta = []
    for i in range(n_trials):
        model = VGG_A_BatchNorm().to(device)
        results_with_bn_beta.append(
            measure_beta_smoothness(model, train_loader, criterion,
                                    max_distance=0.5, n_samples=15))
    print(f"  {n_trials} trials done")

    plot_beta_smoothness(
        results_no_bn_beta, results_with_bn_beta,
        save_path=os.path.join(figures_path, 'fig4c_beta_smoothness.png'))

    # ---- Taylor Error (补充) ----
    print("\n" + "="*60)
    print("Supplementary: Taylor Approximation Error")
    print("="*60)

    taylor_alphas = np.logspace(-6, 0, 20)
    results_no_bn_taylor = []
    results_with_bn_taylor = []
    for i in range(n_trials):
        model = VGG_A().to(device)
        results_no_bn_taylor.append(
            measure_taylor_error(model, train_loader, criterion,
                                 alpha_range=taylor_alphas, n_samples=20))
        model = VGG_A_BatchNorm().to(device)
        results_with_bn_taylor.append(
            measure_taylor_error(model, train_loader, criterion,
                                 alpha_range=taylor_alphas, n_samples=20))

    # ---- JSON 汇总 ----
    import json as _json

    summary = {}

    def _extract_loss_landscape(results):
        alphas = results[0][0].tolist()
        all_losses = np.array([r[1] for r in results])
        return {
            'alphas': alphas,
            'mean_loss': np.mean(all_losses, axis=0).tolist(),
            'std_loss': np.std(all_losses, axis=0).tolist(),
            'initial_loss_mean': float(np.mean([r[2] for r in results])),
        }

    def _extract_grad_pred(results):
        alphas = results[0][0].tolist()
        all_diffs = np.array([r[1] for r in results])
        return {
            'alphas': alphas,
            'mean_grad_diff': np.mean(all_diffs, axis=0).tolist(),
            'std_grad_diff': np.std(all_diffs, axis=0).tolist(),
        }

    def _extract_beta(results):
        dists = results[0][0].tolist()
        all_diffs = np.array([r[1] for r in results])
        all_ratios = np.array([r[2] for r in results])
        return {
            'distances': dists,
            'mean_grad_diff': np.mean(all_diffs, axis=0).tolist(),
            'std_grad_diff': np.std(all_diffs, axis=0).tolist(),
            'mean_beta': np.mean(all_ratios, axis=0).tolist(),
            'std_beta': np.std(all_ratios, axis=0).tolist(),
        }

    def _extract_taylor(results):
        alphas = results[0][0].tolist()
        all_errors = np.array([r[1] for r in results])
        return {
            'alphas': alphas,
            'mean_abs_error': np.mean(all_errors, axis=0).tolist(),
            'std_abs_error': np.std(all_errors, axis=0).tolist(),
        }

    summary['fig4a_loss_landscape'] = {
        'description': 'L(θ-αg) along gradient direction. Paper Figure 4a.',
        'no_bn': _extract_loss_landscape(results_no_bn_loss),
        'with_bn': _extract_loss_landscape(results_with_bn_loss),
    }
    summary['fig4b_gradient_predictiveness'] = {
        'description': '||∇L(θ-αg) - ∇L(θ)|| along gradient direction. Paper Figure 4b.',
        'no_bn': _extract_grad_pred(results_no_bn_pred),
        'with_bn': _extract_grad_pred(results_with_bn_pred),
    }
    summary['fig4c_beta_smoothness'] = {
        'description': '||∇L(θ+δ)-∇L(θ)||/||δ|| along gradient direction. Paper Figure 4c.',
        'no_bn': _extract_beta(results_no_bn_beta),
        'with_bn': _extract_beta(results_with_bn_beta),
    }
    summary['supplementary_taylor_error'] = {
        'description': '|L(θ-αg) - [L(θ)-α||g||²]|. Additional metric.',
        'no_bn': _extract_taylor(results_no_bn_taylor),
        'with_bn': _extract_taylor(results_with_bn_taylor),
    }

    json_path = os.path.join(figures_path, 'gradient_analysis_summary.json')
    with open(json_path, 'w') as f:
        _json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print("ALL MEASUREMENTS COMPLETE")
    print(f"Figures: {figures_path}/")
    print(f"  fig4a_loss_landscape.png")
    print(f"  fig4b_gradient_predictiveness.png")
    print(f"  fig4c_beta_smoothness.png")
    print(f"JSON summary: {json_path}")
    print(f"{'='*60}")
