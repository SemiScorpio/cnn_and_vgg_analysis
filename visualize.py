"""
Task 1: Visualization Utilities
================================
1.5 要求:
  - 滤波器可视化
  - Loss Landscape
  - 网络解释 (Grad-CAM, 混淆矩阵等)
  - 训练曲线
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 无 GUI 后端
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import CIFAR10CNN, get_model_variant


# ============================================================
# 训练曲线
# ============================================================

def plot_training_curves(histories: dict, save_path='training_curves.png',
                         title='Training Curves'):
    """
    绘制训练曲线对比图。
    histories: {label: history_dict}
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))

    for (label, h), color in zip(histories.items(), colors):
        epochs = range(1, len(h['train_loss']) + 1)

        # Train Loss
        axes[0, 0].plot(epochs, h['train_loss'], color=color, label=label, linewidth=1.5)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].legend(fontsize=8)
        axes[0, 0].grid(True, alpha=0.3)

        # Test Loss
        axes[0, 1].plot(epochs, h['test_loss'], color=color, label=label, linewidth=1.5)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Test Loss')
        axes[0, 1].legend(fontsize=8)
        axes[0, 1].grid(True, alpha=0.3)

        # Train Accuracy
        axes[1, 0].plot(epochs, h['train_acc'], color=color, label=label, linewidth=1.5)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy (%)')
        axes[1, 0].set_title('Training Accuracy')
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(True, alpha=0.3)

        # Test Accuracy
        axes[1, 1].plot(epochs, h['test_acc'], color=color, label=label, linewidth=1.5)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy (%)')
        axes[1, 1].set_title('Test Accuracy')
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to {save_path}")


# ============================================================
# 滤波器可视化
# ============================================================

def visualize_filters(model, save_path='filter_vis.png', layer_idx=0, max_filters=64):
    """
    可视化卷积层的滤波器权重。

    满足 1.5 要求：滤波器可视化
    """
    model.eval()

    # 找到第一个 Conv2d 层
    conv_layers = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            conv_layers.append((name, module))

    if layer_idx >= len(conv_layers):
        print(f"Warning: layer_idx {layer_idx} >= {len(conv_layers)} conv layers, using last")
        layer_idx = len(conv_layers) - 1

    name, conv = conv_layers[layer_idx]
    weights = conv.weight.detach().cpu().numpy()
    # weights: [out_channels, in_channels, kernel_h, kernel_w]

    out_channels = min(weights.shape[0], max_filters)
    in_channels = weights.shape[1]

    grid_size = int(np.ceil(np.sqrt(out_channels)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    axes = axes.flatten()

    for i in range(out_channels):
        # 取第一个输入通道（灰度化）或 RGB 平均
        if in_channels == 3:
            filt = np.transpose(weights[i], (1, 2, 0))  # [H, W, 3]
            filt = (filt - filt.min()) / (filt.max() - filt.min() + 1e-8)
        else:
            filt = weights[i].mean(axis=0)
            filt = (filt - filt.min()) / (filt.max() - filt.min() + 1e-8)

        axes[i].imshow(filt if in_channels == 3 else filt, cmap='viridis')
        axes[i].axis('off')

    for i in range(out_channels, len(axes)):
        axes[i].axis('off')

    plt.suptitle(f'Conv Filters: {name}\n({conv.in_channels}→{conv.out_channels} channels, {conv.kernel_size} kernel)',
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Filter visualization saved to {save_path}")


# ============================================================
# 特征图可视化
# ============================================================

@torch.no_grad()
def visualize_feature_maps(model, input_image, save_path='feature_maps.png', max_maps=16):
    """
    可视化中间层特征图（对给定输入图像的响应）

    满足 1.5 要求：网络解释
    """
    model.eval()

    # 收集各层的特征图
    activations = {}
    hooks = []

    def hook_fn(name):
        def fn(module, input, output):
            activations[name] = output.detach()
        return fn

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.ReLU, nn.BatchNorm2d)):
            hooks.append(module.register_forward_hook(hook_fn(name)))

    # Forward
    device = next(model.parameters()).device
    if isinstance(input_image, np.ndarray):
        input_image = torch.from_numpy(input_image).float()
    input_image = input_image.unsqueeze(0).to(device) if input_image.dim() == 3 else input_image.to(device)
    model(input_image)

    # 移除 hooks
    for h in hooks:
        h.remove()

    # 绘制
    n_layers = len(activations)
    fig, axes = plt.subplots(n_layers, max_maps, figsize=(2 * max_maps, 2 * n_layers))

    if n_layers == 1:
        axes = axes.reshape(1, -1)

    for row, (name, act) in enumerate(activations.items()):
        fmaps = act[0].cpu()  # [C, H, W]
        n_show = min(fmaps.shape[0], max_maps)
        for col in range(n_show):
            fmap = fmaps[col].numpy()
            axes[row, col].imshow(fmap, cmap='viridis')
            axes[row, col].axis('off')
        for col in range(n_show, max_maps):
            axes[row, col].axis('off')
        axes[row, 0].set_ylabel(name[:20], fontsize=8, rotation=0, labelpad=20)

    plt.suptitle('Feature Maps Across Layers', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Feature maps saved to {save_path}")


# ============================================================
# 混淆矩阵
# ============================================================

@torch.no_grad()
def plot_confusion_matrix(model, dataloader, device,
                          save_path='confusion_matrix.png',
                          class_names=None):
    """
    绘制混淆矩阵 — 网络解释 (1.5)
    """
    if class_names is None:
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck']

    model.eval()
    all_preds = []
    all_targets = []

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        _, preds = outputs.max(1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(targets.numpy())

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(all_targets, all_preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_norm, cmap='Blues')

    # 标注
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            text = f'{cm_norm[i, j]:.2f}' if cm_norm[i, j] > 0.5 else f'{cm_norm[i, j]:.2f}'
            color = 'white' if cm_norm[i, j] > 0.5 else 'black'
            ax.text(j, i, text, ha='center', va='center', color=color, fontsize=8)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix (Normalized)')

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")

    return cm_norm


# ============================================================
# 模型对比柱状图
# ============================================================

def plot_model_comparison(results: dict, save_path='model_comparison.png'):
    """
    对比不同模型变体的性能 (1.3)
    results: {model_name: {'test_acc': float, 'params': int, 'time_per_epoch': float}}
    """
    names = list(results.keys())
    accs = [results[n]['test_acc'] for n in names]
    params = [results[n]['params'] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy 柱状图
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(names)))
    bars = axes[0].bar(names, accs, color=colors, edgecolor='black', linewidth=0.5)
    axes[0].set_ylabel('Test Accuracy (%)')
    axes[0].set_title('Model Accuracy Comparison')
    axes[0].tick_params(axis='x', rotation=30)
    for bar, acc in zip(bars, accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                     f'{acc:.1f}%', ha='center', fontsize=9)

    # Accuracy vs Parameters 散点图
    scatter = axes[1].scatter(params, accs, c=range(len(names)),
                              cmap='viridis', s=200, edgecolors='black')
    axes[1].set_xlabel('Number of Parameters')
    axes[1].set_ylabel('Test Accuracy (%)')
    axes[1].set_title('Accuracy vs Model Size')
    for i, name in enumerate(names):
        axes[1].annotate(name, (params[i], accs[i]),
                         textcoords="offset points", xytext=(0, 10),
                         ha='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Model comparison saved to {save_path}")


# ============================================================
# Loss Landscape (Task 1 版本)
# ============================================================

def plot_loss_landscape_task1(histories: dict, save_path='loss_landscape.png'):
    """
    对不同学习率（即不同训练轨迹）绘制 loss landscape 带状图。

    满足 1.5 和 2.2.1 的要求
    histories: {label: history_dict} — 通常是同一模型不同 lr 的结果
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))

    for (label, h), color in zip(histories.items(), colors):
        if 'losses_per_step' in h and h['losses_per_step']:
            steps = range(len(h['losses_per_step']))
            values = np.array(h['losses_per_step'])
            # 平滑
            window = max(1, len(values) // 100)
            if window > 1:
                values = np.convolve(values, np.ones(window) / window, mode='valid')
                steps = steps[:len(values)]
            ax.plot(steps, values, color=color, alpha=0.8, linewidth=0.5,
                    label=f'{label}')

    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Loss Landscape: Step-wise Training Loss')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Loss landscape saved to {save_path}")


def plot_loss_variation(histories_dict: dict, save_path='loss_variation.png'):
    """
    绘制 loss 变化范围（fill_between），用于学习率对比实验。

    与 Task 2.2.1 的要求一致：
    - 计算同一步中所有模型 loss 的 max/min
    - fill_between 填充区域
    """
    # 对齐所有 history 到相同长度
    all_losses = []
    min_len = float('inf')
    for label, h in histories_dict.items():
        losses = h.get('losses_per_step', h.get('train_loss', []))
        all_losses.append((label, losses))
        min_len = min(min_len, len(losses))

    # 截断到最短
    all_losses = [(l, lst[:min_len]) for l, lst in all_losses]

    # 计算 max/min curves
    loss_matrix = np.array([lst for _, lst in all_losses])
    max_curve = np.max(loss_matrix, axis=0)
    min_curve = np.min(loss_matrix, axis=0)
    steps = range(min_len)

    fig, ax = plt.subplots(figsize=(12, 6))

    # fill_between
    ax.fill_between(steps, min_curve, max_curve, alpha=0.3, color='blue',
                    label='Loss variation range')

    # 单独画每条曲线
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_losses)))
    for (label, losses), color in zip(all_losses, colors):
        ax.plot(steps, losses, color=color, alpha=0.6, linewidth=0.8, label=label)

    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Loss Landscape: Variation Across Learning Rates')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    # ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Loss variation plot saved to {save_path}")


# ============================================================
# Grad-CAM 可视化
# ============================================================

class GradCAM:
    """
    Grad-CAM: Gradient-weighted Class Activation Mapping

    用法:
        gradcam = GradCAM(model, target_layer)
        heatmap = gradcam(input_image, target_class=None)
        result = gradcam.overlay(input_image, heatmap)
    """

    def __init__(self, model, target_layer=None):
        """
        Args:
            model: nn.Module
            target_layer: 目标卷积层名称，为 None 则自动找最后一个 Conv2d
        """
        self.model = model
        self.model.eval()

        self.activations = None
        self.gradients = None
        self.hook_handles = []

        # 找到目标层
        if target_layer is None:
            target_layer = self._find_last_conv()
        self.target_layer = target_layer

        # 注册 hooks
        self._register_hooks()

    def _find_last_conv(self):
        """自动找到最后一个 Conv2d 层"""
        last_conv = None
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is None:
            raise ValueError("No Conv2d layer found in model")
        return last_conv

    def _register_hooks(self):
        """注册 forward 和 backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.hook_handles.append(
            self.target_layer.register_forward_hook(forward_hook))
        self.hook_handles.append(
            self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []

    @torch.no_grad()
    def __call__(self, input_image, target_class=None):
        """
        生成 Grad-CAM 热力图。

        Args:
            input_image: [1, C, H, W] 或 [C, H, W] tensor
            target_class: int — 目标类别，None 则使用模型预测的最高分类别

        Returns:
            heatmap: [H, W] numpy array (0~1), 与输入图像空间尺寸对齐
        """
        if input_image.dim() == 3:
            input_image = input_image.unsqueeze(0)

        input_image = input_image.to(next(self.model.parameters()).device)
        input_image.requires_grad_()

        # Forward
        output = self.model(input_image)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward (只对目标类)
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        # 计算 Grad-CAM 权重
        # weights = global average pooling of gradients
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]

        weights = gradients.mean(dim=(1, 2))  # [C]

        # 加权组合
        cam = torch.zeros(activations.shape[1:], dtype=activations.dtype,
                          device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # ReLU
        cam = F.relu(cam)

        # 归一化
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        # 上采样到输入尺寸
        cam = cam.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        cam = F.interpolate(cam, size=(input_image.shape[2], input_image.shape[3]),
                            mode='bilinear', align_corners=False)
        heatmap = cam.squeeze().cpu().numpy()

        return heatmap

    def overlay(self, image_tensor, heatmap, alpha=0.5):
        """
        将热力图叠加到原图上。

        Args:
            image_tensor: [C, H, W] tensor (可为归一化后的)
            heatmap: [H, W] numpy array
            alpha: 叠加透明度

        Returns:
            overlay: [H, W, 3] numpy array (uint8)
        """
        # 反归一化 (假设用了 CIFAR-10 标准归一化)
        mean = np.array([0.4914, 0.4822, 0.4465])
        std = np.array([0.2470, 0.2435, 0.2616])

        img = image_tensor.cpu().numpy()
        img = np.transpose(img, (1, 2, 0))  # [H, W, C]
        img = img * std + mean  # 反归一化
        img = np.clip(img, 0, 1)

        # 热力图 → RGB
        heatmap_colored = plt.cm.jet(heatmap)[:, :, :3]  # [H, W, 3]

        # 叠加
        overlay = img * (1 - alpha) + heatmap_colored * alpha
        overlay = np.clip(overlay, 0, 1)

        return (overlay * 255).astype(np.uint8)


def generate_gradcam_grid(model, dataloader, device, class_names=None,
                          save_path='gradcam_grid.png', n_samples=10):
    """
    为多张测试图片生成 Grad-CAM 网格图。

    每行: 原图 | Grad-CAM 热力图 | 叠加图
    """
    if class_names is None:
        class_names = ['airplane', 'auto', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck']

    model.eval()

    # 找到最后一个 conv 层
    gradcam = GradCAM(model)

    images_collected = []
    targets_collected = []
    preds_collected = []

    # 从 dataloader 采样
    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        with torch.no_grad():
            outputs = model(inputs)
            _, preds = outputs.max(1)
        for i in range(inputs.size(0)):
            if len(images_collected) < n_samples:
                images_collected.append(inputs[i].cpu())
                targets_collected.append(targets[i].item())
                preds_collected.append(preds[i].item())
            else:
                break
        if len(images_collected) >= n_samples:
            break

    # 生成 Grad-CAM
    n_cols = 3  # 原图 | 热力图 | 叠加
    n_rows = min(n_samples, len(images_collected))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(9, 3 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for row in range(n_rows):
        img_tensor = images_collected[row]
        true_label = targets_collected[row]
        pred_label = preds_collected[row]

        # 生成热力图
        heatmap = gradcam(img_tensor.unsqueeze(0).to(device),
                          target_class=pred_label)
        overlay = gradcam.overlay(img_tensor, heatmap)

        # 原图
        mean = np.array([0.4914, 0.4822, 0.4465])
        std = np.array([0.2470, 0.2435, 0.2616])
        orig = img_tensor.numpy().transpose(1, 2, 0) * std + mean
        orig = np.clip(orig, 0, 1)

        axes[row, 0].imshow(orig)
        axes[row, 0].set_title(f'True: {class_names[true_label]}', fontsize=9)
        axes[row, 0].axis('off')

        axes[row, 1].imshow(heatmap, cmap='jet')
        axes[row, 1].set_title(f'Pred: {class_names[pred_label]}', fontsize=9)
        axes[row, 1].axis('off')

        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title('Overlay', fontsize=9)
        axes[row, 2].axis('off')

    gradcam.remove_hooks()
    plt.suptitle('Grad-CAM Visualization', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Grad-CAM grid saved to {save_path}")


# ============================================================
# t-SNE 特征可视化
# ============================================================

@torch.no_grad()
def extract_features(model, dataloader, device, max_samples=2000):
    """
    提取模型倒数第二层的特征向量。

    Returns:
        features: [N, D] numpy array
        labels: [N] numpy array
    """
    model.eval()

    # 找到倒数第二层（classifier 的最后一层 Linear 之前）
    # 对 CIFAR10CNN: 取 global_pool 之后的特征
    # 对 ResNet: 取 fc 之前的 avgpool 输出

    all_features = []
    all_labels = []

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        all_labels.append(targets.numpy())

        if hasattr(model, 'global_pool') and hasattr(model, 'features'):
            # CIFAR10CNN: 取 global_pool 后、classifier 前的特征
            x = model.features(inputs)
            x = model.global_pool(x)
            features = x.view(x.size(0), -1)
        elif hasattr(model, 'avgpool') and hasattr(model, 'fc'):
            # ResNet: 取 avgpool 后、fc 前的特征
            x = F.relu(model.bn1(model.conv1(inputs)))
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)
            x = model.avgpool(x)
            features = x.view(x.size(0), -1)
        else:
            # 通用 fallback: 去掉最后一层
            output = model(inputs)
            # 使用 hook 获取中间特征
            features_list = []

            def hook_fn(module, input, output):
                features_list.append(output.detach())

            # 找最后一个 Linear 之前
            last_linear = None
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    last_linear = module

            if last_linear is not None:
                # 注册 hook 到倒数第二个 Linear
                prev_module = None
                for name, module in model.named_modules():
                    if isinstance(module, nn.Linear):
                        if module is last_linear and prev_module is not None:
                            handle = prev_module.register_forward_hook(hook_fn)
                            model(inputs)
                            handle.remove()
                            features = features_list[0].view(inputs.size(0), -1)
                            break
                        prev_module = module
                else:
                    features = output  # fallback
            else:
                features = output

        all_features.append(features.cpu().numpy())

        if sum(len(f) for f in all_features) >= max_samples:
            break

    features = np.concatenate(all_features, axis=0)[:max_samples]
    labels = np.concatenate(all_labels, axis=0)[:max_samples]

    return features, labels


def plot_tsne(model, dataloader, device, save_path='tsne_features.png',
              max_samples=2000, class_names=None, perplexity=30):
    """
    t-SNE 特征可视化。

    提取模型倒数第二层特征，降维到2D，按类别着色。
    """
    if class_names is None:
        class_names = ['airplane', 'auto', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck']

    from sklearn.manifold import TSNE

    print("Extracting features...")
    features, labels = extract_features(model, dataloader, device,
                                        max_samples=max_samples)
    print(f"Features extracted: {features.shape}")

    print("Running t-SNE (this may take a minute)...")
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42,
                n_iter=1000, verbose=0)
    features_2d = tsne.fit_transform(features)
    print("t-SNE complete.")

    # 绘制
    fig, ax = plt.subplots(figsize=(12, 10))

    n_classes = len(class_names)
    colors = plt.cm.tab10(np.linspace(0, 1, n_classes))

    for cls_idx in range(n_classes):
        mask = labels == cls_idx
        if mask.sum() > 0:
            ax.scatter(features_2d[mask, 0], features_2d[mask, 1],
                       c=[colors[cls_idx]], label=class_names[cls_idx],
                       s=15, alpha=0.6, edgecolors='none')

    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.set_title('t-SNE Visualization of Learned Features',
                 fontsize=14, fontweight='bold')
    ax.legend(markerscale=2, fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"t-SNE plot saved to {save_path}")

    return features_2d, labels


# ============================================================
# 综合可视化入口
# ============================================================

def generate_all_visualizations(model, trainloader, testloader, device,
                                save_dir='./results/task1/figures',
                                class_names=None):
    """
    为训练好的模型生成全套可视化：
    - 混淆矩阵
    - Grad-CAM 热力图
    - t-SNE 特征分布
    - 滤波器可视化
    """
    os.makedirs(save_dir, exist_ok=True)

    print("\n" + "="*50)
    print("Generating comprehensive visualizations...")
    print("="*50)

    # 1. 混淆矩阵
    print("\n[1/4] Confusion Matrix...")
    plot_confusion_matrix(model, testloader, device,
                          save_path=os.path.join(save_dir, 'confusion_matrix.png'),
                          class_names=class_names)

    # 2. Grad-CAM
    print("\n[2/4] Grad-CAM...")
    try:
        generate_gradcam_grid(model, testloader, device,
                              save_path=os.path.join(save_dir, 'gradcam_grid.png'),
                              class_names=class_names, n_samples=10)
    except Exception as e:
        print(f"  Grad-CAM failed (model may not support it): {e}")

    # 3. t-SNE
    print("\n[3/4] t-SNE...")
    try:
        plot_tsne(model, testloader, device,
                  save_path=os.path.join(save_dir, 'tsne_features.png'),
                  max_samples=2000, class_names=class_names)
    except Exception as e:
        print(f"  t-SNE failed: {e}")

    # 4. 滤波器可视化
    print("\n[4/4] Filter Visualization...")
    try:
        visualize_filters(model,
                          save_path=os.path.join(save_dir, 'filter_vis.png'))
    except Exception as e:
        print(f"  Filter visualization failed: {e}")

    print(f"\nAll visualizations saved to {save_dir}/")


if __name__ == '__main__':
    print("Visualization module loaded. Use functions directly in your experiment scripts.")
    print("\nAvailable functions:")
    for name in dir():
        obj = globals().get(name)
        if callable(obj) and not name.startswith('_'):
            doc = (obj.__doc__ or '').strip().split('\n')[0]
            print(f"  - {name}(): {doc}")
