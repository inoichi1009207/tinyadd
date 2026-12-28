"""TinyAdd 训练入口。每完成一段，运行 python lab_check.py。

先看原始数据。以下例子中 N = 3 道题，B = 当前批的题数。
    pairs = [(5, 3), (7, 1), (255, 1)]  # list[tuple[int, int]]
    pairs[0]                             # (5, 3)，一个 Python 元组
    a, b = pairs[0]                      # 5 和 3，两个 int

main 中的 split(42) 返回 parts = (train_pairs, val_pairs, test_pairs)。
这三项各自都是上面那种列表。fit() 每次只把其中一份传给 make_loader。

列表、数据集、加载器、张量的区别可以直接试出来。前四行在 A 写好后即可运行。
    pairs = [(5, 3), (7, 1), (255, 1)]
    ds = AdditionDataset(pairs)
    x, y = ds[0]
    print(type(pairs), type(pairs[0]), x.shape, y.shape)  # list、tuple、[16]、[9]

B 写好后再试下面两行。
    loader = make_loader(pairs, batch_size=2, training=False)
    X, Y = next(iter(loader))  # 第一批，X 是 [2,16]，Y 是 [2,9]

类型标注只说明约定，不会自动转换数据。形状写在各函数的说明里。
"""

import argparse
from pathlib import Path
from datetime import datetime
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import student as s
from splits import split


class AdditionDataset(Dataset):
    """A · 把整数对列表包装成可以按下标取题的 Dataset。

    调用 AdditionDataset(pairs) 得到一个数据集对象 ds。
    例如可以把列表存在 self.pairs 中。这个属性由你自己命名。
    """

    def __init__(self, pairs: list[tuple[int, int]]) -> None:
        """输入 N 个 (a,b)，每个整数在 0～255 之间。保存列表，方法本身返回 None。"""
        # 保存传进来的整数对。只需一个实例属性。
        self.pairs = pairs

    def __len__(self) -> int:
        """调用 len(ds) 时返回题目总数 N。例如有三道题就返回 3，与批大小无关。"""
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """输入单个下标。ds[0] 等价于向此方法传入 index=0。

        以第一道题 (5, 3) 为例，a 和 b 是整数，prob 和 res 是两个整数列表。
        返回 (x, y)，均为 CPU float32 张量。此时还没有批次维。
            x.shape == (16,)    前 8 位是 5，后 8 位是 3
            y.shape == (9,)     表示 8，只有 y[3] 为 1
        """
        # 取第 index 对，调用 s.make_example，将两个列表分别转成 CPU float32 张量。
        a, b = self.pairs[index]
        x, y = s.make_example(a, b)
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def make_loader(pairs: list[tuple[int, int]], batch_size: int, training: bool) -> DataLoader:
    """B · 给一份原始题目列表，返回可以分批遍历它的 DataLoader 对象。

    输入
        pairs       普通列表，如 [(5, 3), (7, 1), (255, 1)]。每个元素是一道题。
        batch_size  正整数，每批最多取几道题。由调用者指定，别写死 2 或 32。
        training    True 打乱训练题，False 让验证和测试顺序固定。保留末批。

    输出
        函数直接返回一个 DataLoader。遍历它时，每批可以解包出 X 和 Y。
        X 为 float32 [B,16]，Y 为 float32 [B,9]，B 是本批实际题数。
        输入的列表由 AdditionDataset 保存，取题时 __getitem__ 才产生张量。

    写好后，在同目录的 Python 交互窗口中试
        from fit import make_loader
        pairs = [(5, 3), (7, 1), (255, 1)]
        loader = make_loader(pairs, 2, False)
        print(len(loader.dataset), len(loader))     # 3 道题，2 个批次
        for X, Y in loader:
            print(tuple(X.shape), tuple(Y.shape))
        # (2, 16) (2, 9)
        # (1, 16) (1, 9)

    同样三道题，batch_size=32 时只产生一批，形状是 [3,16]、[3,9]。
    """
    # 先创建数据集，再把它交给 DataLoader。无需自己循环或 stack。
    dataset = AdditionDataset(pairs)
    return DataLoader(dataset, batch_size=batch_size, shuffle=training, drop_last=False)


def setup(
    device: torch.device, lr: float
) -> tuple[nn.Module, nn.BCEWithLogitsLoss, torch.optim.Adam]:
    """C2 · 一次实验只初始化一次。

    输入 device 是设备对象，如 torch.device("cpu")。lr 是学习率，如 0.001。
    返回三个对象，按顺序解包为 model, loss_fn, optimizer。
        model      s.build_model() 创建的网络，已放到 device，接受 [B,16]。
        loss_fn    BCEWithLogitsLoss 实例。用它比较分数和标签才会得到标量损失。
        optimizer  Adam 实例，管理同一个 model 的参数，学习率为传入的 lr。
    示例 m, criterion, opt = setup(torch.device("cpu"), 0.001)
    """
    model = s.build_model().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    return model, loss_fn, optimizer


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """E2 · 在一份验证集或测试集上统计准确率。

    输入 model 是放在 device 上的网络。loader 非空，每批提供两个 CPU 张量，
    形状是 [B,16] 和 [B,9]。device 指定预测时使用的设备。
    返回 (逐位正确率, 整题正确率)，都是 0 到 1 的 Python float。
    例子 3 道题中只有 1 题错了 1 位，s.counts 跨批累加得到 (26, 2)，
    本函数返回 (26/27, 2/3)。进入评估模式，不记录梯度、不更新权重。
    """
    # 进入评估模式，关闭本次评估的梯度记录。
    # 遍历批次，移动数据，调用模型，再调用 s.counts。
    # 累加正确数和总数，离开循环才求比率。不要更新参数。
    model.eval()
    correct_bits = correct_examples = total_bits = total_examples = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            bits, exact = s.counts(model(x), y)
            correct_bits += bits
            correct_examples += exact
            total_bits += y.numel()
            total_examples += len(y)
    return correct_bits / total_bits, correct_examples / total_examples


def roundtrip(model: nn.Module, path: Path, device: torch.device) -> nn.Module:
    """F · 保存模型状态并重载。

    输入 model 是训练好的网络，path 是文件路径，如 Path("model.pt")，
    device 是新模型的目标设备。调用方已建立父目录。
    写入 path，返回一个载入相同权重、处于 eval 模式的新网络。
    例子 restored = roundtrip(model, path, device)，restored is model 应为 False。
    """
    # 用 state_dict，加载时指定 map_location 和 weights_only=True。
    torch.save(model.state_dict(), path)
    restored = s.build_model().to(device)
    restored.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return restored.eval()


def fit(
    parts: tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]],
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    path: Path,
) -> tuple[list[tuple[float, float, float]], tuple[float, float]]:
    """G · 组织一次完整训练，包含验证、存取和测试。

    输入
        parts       三个列表组成的元组。缩小示例为
                    ([(5, 3), (7, 1)], [(4, 4)], [(255, 1)])。
                    解包后 train_pairs 就是 [(5, 3), (7, 1)]，可以传给 make_loader。
        device      模型和计算所在设备，如 torch.device("cuda")。
        epochs      总轮数，如 20。每轮都遍历训练集。
        batch_size  每批最多几题，如 256。
        lr          学习率，如 0.001，传给 setup。
        path        保存模型状态的 Path 对象，传给 roundtrip。

    输出 (history, test_metrics)
        history 是长度为 epochs 的列表，每项为 (训练损失, 验证逐位准确率, 验证整题准确率)。
        test_metrics 是重载后得到的 (测试逐位准确率, 测试整题准确率)。
        两轮返回值示意，所有数字均为 Python float，仅用于说明嵌套结构
        ([(0.61, 0.69, 0.03), (0.50, 0.75, 0.06)], (0.74, 0.05))
    """
    train_pairs, val_pairs, test_pairs = parts
    history = []
    # 1. 创建三个 loader，用 setup 初始化一次。
    # 2. 循环 epochs 次，每轮调用 s.train_epoch，接着 evaluate 验证集。
    #    把三个数作为一个元组放进 history。可按需打印轮次。
    # 3. 循环外往返保存一次，拿恢复后的新模型评价测试集一次。
    # 4. 返回历史和测试结果。不要用测试集选轮次。
    train_loader = make_loader(train_pairs, batch_size, True)
    valid_loader = make_loader(val_pairs, batch_size, False)
    test_loader = make_loader(test_pairs, batch_size, False)
    model, loss_fn, optimizer = setup(device, lr)
    for epoch in range(epochs):
        loss = s.train_epoch(model, train_loader, loss_fn, optimizer, device)
        bit, exact = evaluate(model, valid_loader, device)
        history.append((loss, bit, exact))
        print(
            f"Epoch {epoch + 1}/{epochs}  loss={loss:.5f}  val_bit={bit:.2%}  val_exact={exact:.2%}",
            flush=True,
        )
    restored = roundtrip(model, path, device)
    return history, evaluate(restored, test_loader, device)


def main() -> None:
    """命令行入口。无 Python 位置参数，无返回值。读取 --quick、--device、--epochs。

    调用 split(42) 准备三份题目，传给 fit。打印指标，写出 history.csv 和 test.csv。
    模型文件 model.pt 由 fit 调用 roundtrip 保存。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="小数据、两轮，只检查流程")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=20, help="正式训练轮数")
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("轮数应为正")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前解释器没有可用 CUDA，检查虚拟环境或改用 --device cpu")
    device = torch.device("cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 2))
    torch.manual_seed(42)
    # split 返回一个三元组。每个元素都是 list[tuple[int, int]]。
    parts = split(42)
    if args.quick:
        train, valid, test = parts
        parts = train[:257], valid[:65], test[:65]
    epochs, batch_size = (2, 64) if args.quick else (args.epochs, 256)
    tag = "quick" if args.quick else f"e{epochs}_{device}"
    root = Path("runs") / f"basics_{tag}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    root.mkdir(parents=True, exist_ok=False)
    print("设备", device, "数据量", [len(x) for x in parts], "轮数", epochs, flush=True)
    print("输出目录", root, flush=True)
    hist, (bit, exact) = fit(parts, device, epochs, batch_size, 1e-3, root / "model.pt")
    rows = ["epoch,train_loss,val_bit,val_exact"]
    for index, (loss, vb, ve) in enumerate(hist, 1):
        rows.append(f"{index},{loss},{vb},{ve}")

    (root / "history.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "test.csv").write_text(f"bit,exact\n{bit},{exact}\n", encoding="utf-8")
    print(f"test_bit={bit:.2%}   test_exact={exact:.2%}   {root}")
    if args.quick:
        print("小数据只验证流程，成绩不代表正式训练表现。")


if __name__ == "__main__":
    main()
