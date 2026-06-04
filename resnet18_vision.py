"""
为已训练的 ResNet18 生成全套可视化
用法: python viz_resnet18.py --checkpoint results/task1/xxx/arch_resnet18_best.pth
"""

import torch
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import get_model_variant
from train import get_cifar10_loaders # , get_device
from visualize import generate_all_visualizations

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', type=str, required=True,
                    help='模型 checkpoint 路径 (*_best.pth)')
parser.add_argument('--save_dir', type=str, default='./results/task1/figures',
                    help='可视化输出目录')
parser.add_argument('--device', type=str, default='auto')
args = parser.parse_args()
# 设备
if args.device == 'auto':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
else:
    device = torch.device(args.device)
print(f"Using device: {device}")


# 加载模型
print(f"Loading checkpoint: {args.checkpoint}")
checkpoint = torch.load(args.checkpoint, map_location=device)
model = get_model_variant('resnet18').to(device)
model.load_state_dict(checkpoint['model_state_dict'])
print(f"  Epoch: {checkpoint.get('epoch', '?')}, Val Acc: {checkpoint.get('test_acc', '?'):.2f}%")

# 数据加载
_, testloader = get_cifar10_loaders(batch_size=128, num_workers=2, use_augmentation=False)

# 生成可视化
os.makedirs(args.save_dir, exist_ok=True)
generate_all_visualizations(model, None, testloader, device, save_dir=args.save_dir)
print(f"\nDone! Figures saved to: {os.path.abspath(args.save_dir)}/")
