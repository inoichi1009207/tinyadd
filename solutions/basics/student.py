"""TinyAdd · 单条样本、网络、单轮训练和判分。

两个文件搭配使用，进度检查命令是 python lab_check.py。
单道题的路径是 (a, b) 两个整数 → make_example 返回两个整数列表
→ fit.py 的 AdditionDataset.__getitem__ 返回两个 float32 张量。
B 是当前批次里的题数。形状 [B,16] 表示 B 行，每行 16 个输入特征。
第一阶段先写到 counts，longest_carry 留给后续实验。
"""

import torch
from torch import nn


def bits(n: int, width: int) -> list[int]:
    """0a · 输入 n 和 width 都是 Python int。保证 0 <= n < 2**width。
    返回长度为 width 的 Python 列表，每个元素是整数 0 或 1。下标 0 存最低位。

    >>> bits(13, 5)
    [1, 0, 1, 1, 0]
    >>> bits(0, 4)
    [0, 0, 0, 0]

    手算 13 = 1×1 + 0×2 + 1×4 + 1×8 + 0×16。
    列表从左到右放 1、2、4、8、16 的系数，最低位在前。
    """
    # 先准备空列表。循环 width 次，把每次取出的最低位追加进去。
    # 例如 13 & 1 得 1，13 >> 1 得 6。轮到 6 时，最低位是多少？
    # 注意 n 已经变成 0 时也要补够位数。返回列表本身。
    result = []
    for _ in range(width):
        result.append(n & 1)
        n >>= 1
    return result


def make_example(a: int, b: int) -> tuple[list[int], list[int]]:
    """0b · 输入 a、b 是两个 0～255 的 Python 整数，来自 pairs 中的一项。
    返回二元组 (x, y)。x 是长度 16 的 list[int]，y 是长度 9 的 list[int]。
    两个列表都由 0 和 1 组成。调用方会在 __getitem__ 中把它们转成张量。

    >>> x, y = make_example(5, 3)
    >>> x
    [1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0]
    >>> y
    [0, 0, 0, 1, 0, 0, 0, 0, 0]
    >>> make_example(255, 1)[1]
    [0, 0, 0, 0, 0, 0, 0, 0, 1]

    输入 x 的前 8 项表示 5，后 8 项表示 3。标签 y 的 9 项表示 8。
    """
    # 已有 bits。分别给 a、b、a+b 选位宽。两个列表用 + 就能首尾拼接。
    # 注意这里还没有批次维度。
    x = bits(a, 8) + bits(b, 8)
    y = bits(a + b, 9)
    return x, y


def build_model() -> nn.Module:
    """C1 · 函数自身没有输入参数，返回 nn.Sequential 实例，它属于 nn.Module。
    这个返回值是一个可调用的模型。之后调用 m(X) 才需要传入输入张量。
    X 为 float32 [B,16]，m(X) 返回 float32 [B,9] 的原始分数。线性层保留偏置。

    >>> m = build_model()
    >>> z = m(torch.zeros(2, 16))
    >>> z.shape
    torch.Size([2, 9])
    >>> sum(p.numel() for p in m.parameters())
    19849

    同时输入两题，前向传播的形状应依次为
    [2,16] → [2,128] → [2,128] → [2,128] → [2,128] → [2,9]。
    具体分数取决于初始化。即使输入全零，偏置也可能让输出非零。
    """
    # 对照 FashionMNIST 的写法。填 5 个模块，用逗号分隔。
    #   Linear(16 → 128) / ReLU / Linear(128 → 128) / ReLU / Linear(128 → 9)
    # 返回模型对象。实际输出是 9 个 logits，损失函数内部会处理 sigmoid。
    return nn.Sequential(
        nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 9)
    )


def train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """D · 只训练一轮。由 fit.py 中的 fit 调用。

    输入
        model      已移到 device 的网络。model(X) 将 [B,16] 变成 [B,9]。
        loader     非空的训练加载器，每批可解包为 X 和 Y，均为 float32 张量。
                   X 形状 [B,16]，标签 Y 形状 [B,9]。末批 B 可能更小。
        loss_fn    损失函数对象。loss_fn(分数, Y) 给出一个标量张量，形状为 []。
        optimizer  管理此网络参数的优化器。正式实验用 Adam，测试也会传入 SGD。
        device     本次计算的设备，例如 torch.device("cpu")。
    输出 按实际题数加权的整轮平均损失，类型为 Python float。
    副作用 每批更新一次传入模型的参数。返回值不包含模型。

    可手算样例：python examples.py 4
    用零权重、无偏置的 Linear(16,9)，BCEWithLogitsLoss 和 SGD(lr=0.9)。
    三道题都为 1+0，分为 2 题和 1 题两批。每批都要更新权重。
                            第 1 批       第 2 批
        更新前的批均损失     0.693147      0.668460
        更新后 weight[0,0]  0.050000      0.098750
    调用 train_epoch(...) 后应返回约 0.684918，即 (2×0.693147 + 1×0.668460)/3。
    返回值是 Python float。模型本身已被优化器更新，无需返回模型。
    正式任务换成第 03 题的网络和 Adam。这些数字仅用于上面的小样例。
    """
    # 第一步，在循环前调用 model.train()，准备累计损失与样本总数。
    #
    # 第二步，把下面这行变成实际循环，逐个完成里面的小问题。
    # for x, y in loader:
    #     ① 把 x 和 y 放到 device，记得接住 .to(...) 的返回值。
    #     ② 哪个对象负责清掉上一批梯度？用 zero_grad()。
    #     ③ 让模型读 x，分数 z 形状应为 [B,9]。
    #     ④ 把 z 和标签 y 交给 loss_fn，保留标量张量。
    #     ⑤ 对哪个张量调 backward()？谁负责 step()？
    #     ⑥ 取 loss.item() 记账。它是这一批的均值，要乘本批实际题数。
    #
    # 第三步，循环结束才 return。只除一次。不要在此处新建优化器、写 20 轮或调 eval。
    # 想查某个接口，打开 API.md 的 D 节。
    model.train()
    total_loss = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
    return total_loss / n


def counts(logits: torch.Tensor, target: torch.Tensor) -> tuple[int, int]:
    """E1 · 输入是同一设备上的两个 float32 张量，形状都是 [B,9]。
    logits 是模型给出的原始分数，target 是正确答案的 0/1 编码。
    返回 (正确位数, 九位全对的题数)，两个 Python int，范围分别为 0～9B、0～B。
    调用方 evaluate 再将跨批累计的计数转为比例。

    >>> z = torch.tensor([[0., -1., 2., -1., -1., -1., -1., -1., -1.],
    ...                   [1.,  2., 1., -1., -1., -1., -1., -1., -1.]])
    >>> y = torch.tensor([[1., 0., 1., 0., 0., 0., 0., 0., 0.],
    ...                   [0., 1., 0., 0., 0., 0., 0., 0., 0.]])
    >>> counts(z, y)
    (16, 1)

    第一行全对。第二行错了下标 0 和 2，其余 7 位正确。两行合计 9+7 位、1 道。
    """
    # logit >= 0 判为 1，包括恰好为 0。和 target 比较后得到 [B,9] 的布尔表。
    # 逐位看整张表有几个 True。整题先用 .all(dim=1) 压成 [B]，再统计。
    # 计数用 .sum()，标量转 Python 数用 .item()。算百分比由外层负责。
    correct = (logits >= 0) == target
    return correct.sum().item(), correct.all(dim=1).sum().item()


def longest_carry(a: int, b: int) -> int:
    """后续实验 · 输入 a、b 是 0～255 的 Python int。返回 0～8 的整数。
    链长包括产生进位的那一位。按从低到高的顺序扫 8 对原始位。

    >>> longest_carry(7, 1)
    3
    >>> longest_carry(4, 4)
    1
    >>> longest_carry(255, 255)
    1
    >>> longest_carry(2, 1)
    0

    7+1 的原始位对   11  10  10  00  00  00  00  00
    当前链长          1   2   3   0   0   0   0   0
    历史最大          1   2   3   3   3   3   3   3
    """
    # 维护 current 和 best。从 0 开始。00 清零，11 开新链（长度 1）。
    # 01/10 仅在已有链时延长。连续遇到多个 11，每个 11 都独立产生进位。
    # 最后要返回哪个变量？该值只用于分析和分组，不能放进模型输入。
    current = best = 0
    for u, v in zip(bits(a, 8), bits(b, 8)):
        if u == v:
            current = u
        elif current:
            current += 1
        best = max(best, current)
    return best
