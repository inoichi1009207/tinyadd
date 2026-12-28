"""在 basics 目录运行 python lab_check.py。不会读取你的模型或替你跑正式实验。"""

import math
import sys
from pathlib import Path
import tempfile
import traceback
from unittest.mock import patch
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset
import check
import student as s
import fit as f

CPU = torch.device("cpu")
pairs = [(5, 3), (7, 1), (255, 1)]


def data():
    ds = f.AdditionDataset(pairs)
    assert len(ds) == 3, "len 返回题数"
    for i, (a, b) in enumerate(pairs):
        x, y = ds[i]
        assert isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor), "两个列表要分别转成张量"
        assert x.shape == (16,) and y.shape == (9,), "单条样本不要加 batch 维"
        assert x.dtype == y.dtype == torch.float32 and x.device.type == y.device.type == "cpu", (
            "返回 CPU float32"
        )
        assert (x.tolist(), y.tolist()) == s.make_example(a, b), "核对索引和 x,y 顺序"
    print("    ds[0] =", ds[0][0].tolist(), ds[0][1].tolist())


def batch():
    dl = f.make_loader(pairs, 2, False)
    assert isinstance(dl, DataLoader) and isinstance(dl.dataset, f.AdditionDataset)
    assert isinstance(dl.sampler, SequentialSampler), "评估不要打乱"
    batches = list(dl)
    assert [len(x) for x, y in batches] == [2, 1], "记得保留最后一批"
    x, y = batches[0]
    assert torch.equal(x, torch.stack([dl.dataset[0][0], dl.dataset[1][0]]))
    assert torch.equal(y, torch.stack([dl.dataset[0][1], dl.dataset[1][1]]))
    print("    逐批形状", [(list(x.shape), list(y.shape)) for x, y in batches])
    tr = f.make_loader(pairs, 2, True)
    assert isinstance(tr.sampler, RandomSampler) and not tr.drop_last, "训练要打乱并保留末批"


def setup():
    for dev in [CPU] + ([torch.device("cuda")] if torch.cuda.is_available() else []):
        m, crit, opt = f.setup(dev, 0.004)
        assert all(p.device.type == dev.type for p in m.parameters()), "模型设备"
        assert isinstance(crit, nn.BCEWithLogitsLoss) and crit.reduction == "mean", (
            "检查损失类型与默认归约"
        )
        assert isinstance(opt, torch.optim.Adam), "这次基线使用 Adam"
        assert all(g["lr"] == 0.004 for g in opt.param_groups), "使用传入的 lr"
        assert {id(p) for p in m.parameters()} == {
            id(p) for g in opt.param_groups for p in g["params"]
        }, "优化器绑定了另一个模型吗？"
        print(
            "    网络参数",
            sum(p.numel() for p in m.parameters()),
            "优化器",
            type(opt).__name__,
            dev,
        )


def evaluate():
    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            assert not self.training, "缺少 model.eval()"
            assert not torch.is_grad_enabled(), "缺少 torch.no_grad()"
            self.calls += 1
            return x[:, :9]

    m = Probe()
    x = -torch.ones(3, 16)
    x[-1, 0] = 1.0
    loader = DataLoader(TensorDataset(x, torch.zeros(3, 9)), batch_size=2)
    a, b = f.evaluate(m, loader, CPU)
    assert m.calls == 2, "应逐批访问，别在循环里 return"
    assert type(a) is float and type(b) is float, "返回两个 Python float"
    assert math.isclose(a, 26 / 27, abs_tol=1e-6) and math.isclose(b, 2 / 3, abs_tol=1e-6), (
        f"得到 {a}, {b}。应为 26/27 和 2/3，末批只有一道题"
    )
    print(f"    逐位 {a:.4%}，整题 {b:.4%}")


def checkpoint():
    m = s.build_model()
    m.train()
    x = torch.randn(3, 16)
    with tempfile.TemporaryDirectory() as root:
        p = Path(root) / "test.pt"
        other = f.roundtrip(m, p, CPU)
        assert p.is_file() and other is not m and not other.training, (
            "应返回新的 eval 模型，并在指定路径保存"
        )
        state = torch.load(p, map_location=CPU, weights_only=True)
        torch.testing.assert_close(state, m.state_dict())
        torch.testing.assert_close(other.state_dict(), state)
        with torch.no_grad():
            torch.testing.assert_close(m.eval()(x), other(x))
    print("    临时文件已清理，重载前后分数一致")


def complete():
    # 记录模型、优化器和数据集身份，核对调用顺序，避免重置权重或拿测试集挑轮次。
    events = []
    train_seen = []
    setup_result = []
    restored = []
    eval_seen = []
    parts = ([(i, 0) for i in range(5)], [(6, 1), (8, 1), (9, 1)], [(10, 2), (11, 2)])

    def record(tag):
        def wrap(fn):
            def call(*args, **kwargs):
                import inspect

                values = tuple(inspect.signature(fn).bind(*args, **kwargs).arguments.values())
                result = fn(*args, **kwargs)
                events.append(tag)
                if tag == "setup":
                    setup_result.append(result)
                if tag == "train":
                    train_seen.append((values, result))
                if tag == "save":
                    restored.append(result)
                if tag == "eval":
                    eval_seen.append((values, result))
                return result

            return call

        return wrap

    with (
        tempfile.TemporaryDirectory() as root,
        patch.object(f, "setup", record("setup")(f.setup)),
        patch.object(s, "train_epoch", record("train")(s.train_epoch)),
        patch.object(f, "evaluate", record("eval")(f.evaluate)),
        patch.object(f, "roundtrip", record("save")(f.roundtrip)),
    ):
        hist, test = f.fit(parts, CPU, 2, 2, 0.003, Path(root) / "model.pt")
    assert events == ["setup", "train", "eval", "train", "eval", "save", "eval"], (
        f"顺序为 {events}。每轮训练再验证，最后保存、重载、测试一次"
    )
    m, loss, opt = setup_result[0]
    assert opt.param_groups[0]["lr"] == 0.003, "fit 要转交外层的学习率"
    for i, (args, result) in enumerate(train_seen):
        assert args[0] is m and args[3] is opt and args[2] is loss, (
            "跨轮复用初始化好的模型、损失和优化器"
        )
        assert (
            len(args[1].dataset) == 5
            and args[1].batch_size == 2
            and isinstance(args[1].sampler, RandomSampler)
        )
        assert math.isfinite(result), "损失不是有限数"
        assert eval_seen[i][0][0] is m and len(eval_seen[i][0][1].dataset) == 3
        assert tuple(hist[i]) == (result, *eval_seen[i][1]), (
            "history 每轮保存训练损失和两项验证准确率"
        )
    assert len(hist) == 2 and tuple(test) == tuple(eval_seen[-1][1])
    assert eval_seen[-1][0][0] is restored[0] and len(eval_seen[-1][0][1].dataset) == 2, (
        "最后使用新模型和测试集"
    )
    print("    两轮小实验通过。初始化一次、验证两次、重载后测试一次。")


tasks = [
    (
        "输入与标签 / student.py",
        lambda: (check.check1(), check.check2()),
        "先确认 bits 和 make_example。",
    ),
    ("A 单样本 / fit.py", data, "每次按下标取一道题并转成两个浮点张量。"),
    ("B 组 batch / fit.py", batch, "创建一个 DataLoader，试着预测三条数据分两批时的形状。"),
    ("C 网络 / student.py", check.check3, "补 build_model。"),
    ("C 初始化 / fit.py", setup, "模型、损失、优化器依次创建。"),
    (
        "D 一轮训练 / student.py",
        check.check4,
        "补 train_epoch。用 python examples.py 4 --mine 看两次更新。",
    ),
    ("E 判分 / student.py", check.check5, "补 counts。"),
    ("E 评估 / fit.py", evaluate, "不要把不同大小批次的正确率直接平均。"),
    ("F 存取 / fit.py", checkpoint, "用 state_dict 将参数放进新模型。"),
    ("G 总流程 / fit.py", complete, "看 TRAIN.md 最后一节的外层循环。"),
]
if __name__ == "__main__":
    if not __debug__:
        sys.exit("请移除 -O，让断言生效")
    for name, func, hint in tasks:
        torch.manual_seed(42)
        try:
            func()
        except Exception as e:
            print("下一步", name)
            if isinstance(e, NotImplementedError):
                print(e)
            else:
                traceback.print_exc(file=sys.stdout)
            print(hint)
            sys.exit(1)
        print("通过", name)
    print("现在可运行 python fit.py --quick，再运行 python fit.py。")
