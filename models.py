"""
Task 1: CIFAR-10 CNN Models
=============================
包含项目要求的所有组件:
  必选: FC, Conv2d, Pooling, Activation
  可选: BatchNorm, Dropout, Residual Connection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def get_num_parameters(model):
    """计算模型总参数量"""
    return sum(p.numel() for p in model.parameters())


# ============================================================
# 基础模块
# ============================================================

class ResidualBlock(nn.Module):
    """残差块 — 可选组件 1.2(c)"""
    def __init__(self, in_channels, out_channels, stride=1, use_bn=True, activation='relu'):
        super().__init__()
        self.use_bn = use_bn

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=not use_bn)
        self.bn1 = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=not use_bn)
        self.bn2 = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()

        # shortcut: 如果维度不匹配，用1x1卷积调整
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=not use_bn),
                nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
            )
        else:
            self.shortcut = nn.Identity()

        self.act = get_activation(activation)

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.act(out)
        return out


def get_activation(name='relu'):
    """获取激活函数 — 1.3(c) 不同激活函数"""
    name = name.lower()
    if name == 'relu':
        return nn.ReLU(inplace=True)
    elif name == 'leaky_relu':
        return nn.LeakyReLU(0.1, inplace=True)
    elif name == 'elu':
        return nn.ELU(inplace=True)
    elif name == 'selu':
        return nn.SELU(inplace=True)
    elif name == 'gelu':
        return nn.GELU()
    elif name == 'silu' or name == 'swish':
        return nn.SiLU(inplace=True)
    elif name == 'mish':
        return nn.Mish(inplace=True)
    elif name == 'tanh':
        return nn.Tanh()
    elif name == 'sigmoid':
        return nn.Sigmoid()
    else:
        raise ValueError(f"Unknown activation: {name}")


def get_pooling(name='max', **kwargs):
    """获取池化层 — 1.1(c)"""
    name = name.lower()
    if name == 'max':
        return nn.MaxPool2d(**kwargs)
    elif name == 'avg':
        return nn.AvgPool2d(**kwargs)
    else:
        raise ValueError(f"Unknown pooling: {name}")


# ============================================================
# 主模型: 可配置 CNN
# ============================================================

class CIFAR10CNN(nn.Module):
    """
    可配置的 CNN 模型，用于 CIFAR-10 分类。

    满足 Task 1 所有要求:
      1.1 必选: FC, Conv2d, Pooling, Activation  ✓
      1.2 可选: BatchNorm, Dropout, Residual, ...
      1.3 必做: 不同 neurons/filters, loss, activation
    """

    def __init__(self, config: dict = None):
        """
        Args:
            config: dict with keys:
                - conv_channels: list of int, 每层卷积输出通道数
                - fc_units: list of int, 全连接层单元数
                - activation: str, 激活函数名
                - use_bn: bool, 是否使用 BatchNorm (1.2a)
                - use_dropout: bool, 是否使用 Dropout (1.2b)
                - dropout_rate: float, dropout 概率
                - use_residual: bool, 是否使用残差连接 (1.2c)
                - pool_type: str, 池化类型 'max' or 'avg'
                - input_channels: int, 输入通道数 (CIFAR-10 = 3)
                - num_classes: int, 类别数 (CIFAR-10 = 10)
        """
        super().__init__()

        if config is None:
            config = {}

        # 默认配置
        conv_channels = config.get('conv_channels', [64, 128, 256])
        fc_units = config.get('fc_units', [512, 256])
        activation = config.get('activation', 'relu')
        use_bn = config.get('use_bn', True)
        use_dropout = config.get('use_dropout', True)
        dropout_rate = config.get('dropout_rate', 0.3)
        use_residual = config.get('use_residual', False)
        pool_type = config.get('pool_type', 'max')
        input_channels = config.get('input_channels', 3)
        num_classes = config.get('num_classes', 10)

        self.config = config
        self.use_residual = use_residual

        # ---- 构建卷积部分 ----
        layers = []
        in_ch = input_channels

        for i, out_ch in enumerate(conv_channels):
            if use_residual and i > 0:
                # 残差块 (内含两个卷积 + BN + 跳跃连接)
                stride = 2 if i > 0 else 1
                layers.append(ResidualBlock(in_ch, out_ch, stride=stride,
                                            use_bn=use_bn, activation=activation))
            else:
                # 标准卷积块: Conv → BN → Activation → Pool
                layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3,
                                        padding=1, bias=not use_bn))
                if use_bn:
                    layers.append(nn.BatchNorm2d(out_ch))
                layers.append(get_activation(activation))
                layers.append(get_pooling(pool_type, kernel_size=2, stride=2))

            if use_dropout and not use_residual:
                layers.append(nn.Dropout2d(dropout_rate * 0.5))

            in_ch = out_ch

        self.features = nn.Sequential(*layers)

        # ---- 计算 flatten 后的大小 ----
        self._feature_size = self._compute_feature_size(input_channels)

        # ---- 构建全连接部分 ----
        classifier_layers = []
        in_features = self._feature_size

        # 全局平均池化（在 classifier 之前做，减少参数）
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        in_features = conv_channels[-1]  # GAP 后尺寸 = 最后一个 conv 的通道数

        for i, units in enumerate(fc_units):
            classifier_layers.append(nn.Linear(in_features, units))
            if use_bn:
                classifier_layers.append(nn.BatchNorm1d(units))
            classifier_layers.append(get_activation(activation))
            if use_dropout:
                classifier_layers.append(nn.Dropout(dropout_rate))
            in_features = units

        # 输出层
        classifier_layers.append(nn.Linear(in_features, num_classes))

        self.classifier = nn.Sequential(*classifier_layers)

        # 权重初始化
        self._init_weights()

    def _compute_feature_size(self, input_channels):
        """计算卷积输出 flatten 后的大小（用于 debug）"""
        with torch.no_grad():
            x = torch.zeros(1, input_channels, 32, 32)
            x = self.features(x)
            return int(np.prod(x.shape[1:]))

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ============================================================
# ResNet (CIFAR-10 优化版)
# ============================================================
# 针对 32×32 输入做的修改:
#   1. conv1: 7×7→3×3, stride 2→1, 去掉 maxpool
#      → 保留空间信息, 适合小尺寸图像
#   2. 标准 BasicBlock 堆叠

class BasicBlock(nn.Module):
    """ResNet 基础残差块 (用于 ResNet18/34)"""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        # shortcut: 维度不匹配时用 1×1 卷积对齐
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    """
    ResNet 适配 CIFAR-10 (32×32 输入)

    与标准 ResNet 的区别:
    - conv1 改为 3×3 stride=1 (保留 32×32 特征图)
    - 去掉 maxpool (标准 ResNet 用于 224×224 下采样)
    - 满足 Task 1 所有必选组件要求
    """

    def __init__(self, block, num_blocks, num_classes=10):
        """
        Args:
            block: BasicBlock (ResNet18/34) 或 Bottleneck (ResNet50+)
            num_blocks: 每层的 block 数量, 如 [2,2,2,2] 为 ResNet18
            num_classes: 类别数
        """
        super().__init__()
        self.in_planes = 64

        # CIFAR-10 适配: 3×3 conv, stride=1, 无 maxpool
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._init_weights()

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


def ResNet18(num_classes=10):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)


def ResNet34(num_classes=10):
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes)


# ============================================================
# 预定义模型变体
# ============================================================

def get_model_variant(name='base') -> nn.Module:
    """
    获取预定义的模型变体。

    CNN 变体 (CIFAR10CNN):
      small, base, large, residual, no_bn, no_dropout, optimized

    ResNet 变体 (CIFAR-10 优化版):
      resnet18, resnet34
    """
    # ResNet 独立处理（不是 CIFAR10CNN dict config）
    if name == 'resnet18':
        return ResNet18()
    if name == 'resnet34':
        return ResNet34()

    variants = {
        # ---- 基础模型 ----
        'small': {
            'conv_channels': [32, 64],
            'fc_units': [128],
            'activation': 'relu',
            'use_bn': True,
            'use_dropout': True,
            'dropout_rate': 0.3,
            'use_residual': False,
            'pool_type': 'max',
        },

        'base': {
            'conv_channels': [64, 128, 256],
            'fc_units': [512, 256],
            'activation': 'relu',
            'use_bn': True,
            'use_dropout': True,
            'dropout_rate': 0.3,
            'use_residual': False,
            'pool_type': 'max',
        },

        'large': {
            'conv_channels': [64, 128, 256, 512],
            'fc_units': [1024, 512, 256],
            'activation': 'relu',
            'use_bn': True,
            'use_dropout': True,
            'dropout_rate': 0.3,
            'use_residual': False,
            'pool_type': 'max',
        },

        # ---- 带残差的模型 ----
        'residual': {
            'conv_channels': [64, 128, 256],
            'fc_units': [512, 256],
            'activation': 'relu',
            'use_bn': True,
            'use_dropout': True,
            'dropout_rate': 0.3,
            'use_residual': True,
            'pool_type': 'max',
        },

        # ---- 无 BN ----
        'no_bn': {
            'conv_channels': [64, 128, 256],
            'fc_units': [512, 256],
            'activation': 'relu',
            'use_bn': False,
            'use_dropout': True,
            'dropout_rate': 0.3,
            'use_residual': False,
            'pool_type': 'max',
        },

        # ---- 无 Dropout ----
        'no_dropout': {
            'conv_channels': [64, 128, 256],
            'fc_units': [512, 256],
            'activation': 'relu',
            'use_bn': True,
            'use_dropout': False,
            'dropout_rate': 0.0,
            'use_residual': False,
            'pool_type': 'max',
        },

        # ---- 轻量高精度版 ----
        'optimized': {
            'conv_channels': [96, 192, 384],
            'fc_units': [768, 384],
            'activation': 'gelu',
            'use_bn': True,
            'use_dropout': True,
            'dropout_rate': 0.25,
            'use_residual': False,
            'pool_type': 'max',
        },
    }

    config = variants.get(name, variants['base'])
    return CIFAR10CNN(config)


if __name__ == '__main__':
    print("="*60)
    print("CIFAR10CNN 变体")
    print("="*60)
    for name in ['small', 'base', 'large', 'residual', 'no_bn', 'no_dropout', 'optimized']:
        model = get_model_variant(name)
        params = get_num_parameters(model)
        print(f"{name:15s} | params: {params:>10,d}")

        x = torch.randn(4, 3, 32, 32)
        y = model(x)
        assert y.shape == (4, 10), f"Output shape error: {y.shape}"
        print(f"  → Input: {x.shape} → Output: {y.shape} ✓")

    print("\n" + "="*60)
    print("ResNet 变体 (CIFAR-10 优化)")
    print("="*60)
    for name in ['resnet18', 'resnet34']:
        model = get_model_variant(name)
        params = get_num_parameters(model)
        print(f"{name:15s} | params: {params:>10,d}")

        x = torch.randn(4, 3, 32, 32)
        y = model(x)
        assert y.shape == (4, 10), f"Output shape error: {y.shape}"
        print(f"  → Input: {x.shape} → Output: {y.shape} ✓")
