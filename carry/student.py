"""TinyAdd 进位实验使用的可变位宽模型。"""

import torch
from torch import nn


def bits(n: int, width: int) -> list[int]:
    """最低位在前。"""
    v = []
    for i in range(width):
        v.append(n & 1)
        n >>= 1
    return v


def make_example(a: int, b: int, width: int = 12) -> tuple[list[int], list[int]]:
    """两个 w 位加数拼接成 2w 个输入，答案占 w+1 位。"""
    if not (0 <= a < 2**width and 0 <= b < 2**width):
        raise ValueError("加数超出指定位宽")
    u = bits(a, width)
    v = bits(b, width)
    r = u + v
    k = bits(a + b, width + 1)
    return r, k


def build_model(width: int = 12) -> nn.Module:
    """保留两个 128 维隐藏层，最后一层给出 w+1 个 logits。"""
    m = nn.Sequential(
        nn.Linear(2 * width, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, width + 1),
    )
    return m


def train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """一轮按实际题数加权的平均损失。"""
    model.train()  # 表示现在进入训练模式
    totloss = 0  # 总损失
    n = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        z = model(x)  # 每道题输出 width+1 个分数
        loss = loss_fn(z, y)
        loss.backward()  # 沿计算图反向传播
        optimizer.step()
        totloss += loss.item() * x.size(0)
        n += x.size(0)
    return totloss / n


def counts(logits: torch.Tensor, target: torch.Tensor):
    """返回正确位数、整题全对的题数。"""
    zerone = logits >= 0
    correct = zerone == target
    cnt = correct.sum().item()
    cnt2 = correct.all(dim=1).sum().item()
    return cnt, cnt2
