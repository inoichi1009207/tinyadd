"""全枚举检查两个手工构造的稠密 ReLU 加法器。无需训练或下载题库。"""

import argparse

import torch
from torch import nn


@torch.no_grad()
def build(width=12, *, compress=True):
    """输入顺序为 a 的低位到高位，再接 b 的低位到高位。"""
    if not 1 <= width <= 12:
        raise ValueError("本实验支持 1 到 12 位")
    # 每列先把 a_i 与 b_i 相加。也可以把这个变换合并进后一层。
    columns = torch.eye(width).repeat(1, 2)
    hidden = 3 * width - 1
    fold = nn.Linear(width if compress else 2 * width, hidden)
    out = nn.Linear(hidden, width + 1)
    out.weight.zero_()
    for i in range(width):
        d = 1 << i
        prefix = torch.tensor(
            [1 << j if j <= i else 0 for j in range(width)], dtype=torch.float32
        )
        if not compress:
            prefix = prefix @ columns
        # t, ReLU(t-(3d-1)/2), ReLU(t-(5d-1)/2)。最低位不需要第三项。
        start = 0 if i == 0 else 3 * i - 1
        thresholds = [0, (3 * d - 1) / 2, (5 * d - 1) / 2]
        count = 2 if i == 0 else 3
        for j in range(count):
            fold.weight[start + j].copy_(prefix)
            fold.bias[start + j] = -thresholds[j]
            out.weight[i, start + j] = (1, -2, 2)[j]
        out.bias[i] = 0.5 - d
    # 最后一组的第一个神经元就是两个完整加数之和。
    out.weight[width, start] = 1
    out.bias[width] = 0.5 - (1 << width)
    if not compress:
        return nn.Sequential(fold, nn.ReLU(), out)
    first = nn.Linear(2 * width, width)
    first.weight.copy_(columns)
    first.bias.zero_()
    return nn.Sequential(first, nn.ReLU(), fold, nn.ReLU(), out)


@torch.inference_mode()
def verify(model, width):
    """对全部有序输入逐位比较，额外检查输出距离阈值的最小值。"""
    wrong = 0
    margin = float("inf")
    n = 1 << width
    bits = torch.arange(width)
    for ids in range(0, n * n, 65536):
        indices = torch.arange(ids, min(ids + 65536, n * n))
        a, b = indices // n, indices % n
        x = torch.cat([((v[:, None] >> bits) & 1) for v in (a, b)], dim=1).float()
        expected = ((a + b)[:, None] >> torch.arange(width + 1)) & 1
        logits = model(x)
        wrong += ((logits >= 0) != expected).any(dim=1).sum().item()
        margin = min(margin, logits.abs().amin().item())
    params = sum(p.numel() for p in model.parameters())
    print(
        f"width={width} params={params} pairs={n * n} wrong={wrong} min_abs_logit={margin}",
        flush=True,
    )
    assert wrong == 0 and margin == 0.5


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=12, choices=range(1, 13))
    args = parser.parse_args()
    torch.set_num_threads(2)
    for compressed in (False, True):
        verify(build(args.width, compress=compressed).eval(), args.width)
