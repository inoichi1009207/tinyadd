"""分题检查。可运行 python check.py 4，或者 python check.py core。"""

import argparse
import math
import sys
from collections import Counter
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import student as s

torch.set_num_threads(2)


def check1():
    for w in [1, 4, 8, 9]:
        for n in range(1 << w):
            got = s.bits(n, w)
            assert isinstance(got, list) and len(got) == w, f"bits({n},{w}) 长度或类型不对"
            assert all(type(v) is int and v in (0, 1) for v in got), "元素应为整数 0 或 1"
            assert sum(v * 2**i for i, v in enumerate(got)) == n, f"{n=} {got=} 请检查位序"


def check2():
    for a, b in [(0, 0), (1, 2), (2, 1), (127, 1), (128, 128), (255, 255), (13, 7), (191, 104)]:
        x, y = s.make_example(a, b)
        for v, n, w in [(x, a + 256 * b, 16), (y, a + b, 9)]:
            assert isinstance(v, list) and len(v) == w, f"({a},{b}) 需要长度 {w} 的列表"
            assert all(type(i) is int and i in (0, 1) for i in v), "列表元素应为整数 0 或 1"
            assert sum(t * 2**i for i, t in enumerate(v)) == n, (
                f"({a},{b}) 的输入拼接或和的编码有误"
            )


def check3():
    m = s.build_model()
    assert isinstance(m, nn.Sequential), "返回 nn.Sequential 实例"
    assert [type(l) for l in m] == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear], (
        "检查顺序、激活函数和输出层"
    )
    assert [(l.in_features, l.out_features) for l in m if isinstance(l, nn.Linear)] == [
        (16, 128),
        (128, 128),
        (128, 9),
    ], "检查 in_features 和 out_features"
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 19849, (
        "参数量应为 19849，保留偏置"
    )
    for b in (1, 7):
        z = m(torch.zeros(b, 16))
        assert z.shape == (b, 9) and torch.isfinite(z).all().item(), "输出形状或数值异常"


def check4():
    # 采用独立小模型。这里检查一次更新的效果，不依赖第 3 题。
    x = torch.linspace(-1, 1, 80).reshape(5, 16)
    y = (torch.arange(45).reshape(5, 9) % 3 == 0).float()
    dl = DataLoader(TensorDataset(x, y), batch_size=2)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        m = nn.Linear(16, 9, bias=False).to(dev)
        nn.init.zeros_(m.weight)
        m.eval()
        opt = torch.optim.SGD(m.parameters(), lr=0.35)
        m.weight.grad = torch.ones_like(m.weight)
        r = s.train_epoch(m, dl, nn.BCEWithLogitsLoss(), opt, torch.device(dev))
        assert m.training, "记得 model.train()"
        assert type(r) is float, "返回 Python float，试试 .item()"
        assert math.isclose(r, EXPECTED_LOSS, abs_tol=2e-6), (
            f"返回值 {r:.7f}，应为 {EXPECTED_LOSS:.7f}。检查清梯度、每批更新和末批权重"
        )
        assert math.isclose(m.weight.norm().item(), EXPECTED_NORM, abs_tol=2e-6), (
            "权重更新不符，检查 step 是否每批恰好执行一次"
        )


def check5():
    z = torch.tensor([[0.0, -0.1, 0.2] * 3, [-2.0, 2.0, 3.0] * 3, [0.1, -2.0, -1.0] * 3])
    y = torch.tensor([[1.0, 0.0, 1.0] * 3, [0.0, 1.0, 1.0] * 3, [1.0, 0.0, 0.0] * 3])
    for zz, yy, want in [(z, y, (27, 3)), (z, 1 - y, (0, 0)), (z[:1], y[:1], (9, 1))]:
        got = s.counts(zz, yy)
        assert got == want and all(type(n) is int for n in got), (
            f"期望 {want}，收到 {got}，返回两个 int"
        )
    y[1, 2] = 0
    y[2, :2] = 1 - y[2, :2]
    assert s.counts(z, y) == (24, 1), "两道错题共错 3 位，检查 all 的维度"


def check6():
    for a, b, n in [
        (0, 0, 0),
        (7, 1, 3),
        (127, 1, 7),
        (255, 1, 8),
        (255, 255, 1),
        (85, 85, 1),
        (5, 6, 1),
        (3, 3, 1),
        (13, 7, 2),
    ]:
        assert s.longest_carry(a, b) == n, f"{a}+{b} 的最长进位链为 {n}"
    hist = Counter()
    for a in range(256):
        for b in range(256):
            c = s.longest_carry(a, b)
            assert type(c) is int and 0 <= c <= 8, f"{a=} {b=} 应返回 0 到 8 的整数"
            hist[c] += 1
    assert [hist[i] for i in range(9)] == [6561, 15727, 20208, 12864, 6080, 2560, 1024, 384, 128], (
        f"分布不符 {hist}"
    )


EXPECTED_LOSS = 0.7094679938
EXPECTED_NORM = 0.1340028346
TESTS = [check1, check2, check3, check4, check5, check6]
POINTS = [5, 5, 10, 20, 10, 10]


def check(which):
    if not __debug__:
        raise RuntimeError("请去掉 -O 参数，让断言检查生效。")
    score = 0
    for i in which:
        torch.manual_seed(42)
        try:
            TESTS[i - 1]()
        except Exception as e:
            print(f"[{i}] FAIL  {type(e).__name__} {e}")
        else:
            print(f"[{i}] PASS  +{POINTS[i - 1]}")
            score += POINTS[i - 1]
    total = sum(POINTS[i - 1] for i in which)
    print(f"得分 {score}/{total}")
    return score == total


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "task", nargs="?", default="all", choices=["core", "all", "1", "2", "3", "4", "5", "6"]
    )
    arg = p.parse_args().task
    sys.exit(
        0
        if check(range(1, 6) if arg == "core" else range(1, 7) if arg == "all" else [int(arg)])
        else 1
    )
