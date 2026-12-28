"""运行第二阶段。数据生成练习在 data_lab.py。python fit.py --demo 可直接体验流程。"""

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

import student as s
from carry import longest_carry
from data_lab import make_splits
from audit import verify


class AdditionDataset(Dataset):
    def __init__(self, pairs: list[tuple[int, int]], width: int) -> None:
        self.sets = pairs
        self.width = width

    def __len__(self) -> int:
        return len(self.sets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = self.sets[index]
        prob, res = s.make_example(a, b, self.width)
        x = torch.tensor(prob, dtype=torch.float32)
        y = torch.tensor(res, dtype=torch.float32)
        return x, y


def make_loader(
    pairs: list[tuple[int, int]], batch_size: int, training: bool, width: int
) -> DataLoader:
    st = AdditionDataset(pairs, width)
    loader = DataLoader(st, batch_size=batch_size, shuffle=training)
    return loader


def setup(
    device: torch.device, lr: float, width: int
) -> tuple[nn.Module, nn.BCEWithLogitsLoss, torch.optim.Adam]:
    """C2 · 一次实验只初始化一次。

    输入 device 是设备对象，如 torch.device("cpu")。lr 是学习率，如 0.001。
    返回三个对象，按顺序解包为 model, loss_fn, optimizer。
        model      s.build_model(width) 创建的网络，已放到 device，接受 [B,2*width]。
        loss_fn    BCEWithLogitsLoss 实例。用它比较分数和标签才会得到标量损失。
        optimizer  Adam 实例，管理同一个 model 的参数，学习率为传入的 lr。
    示例 m, criterion, opt = setup(torch.device("cpu"), 0.001, 12)
    """
    md = s.build_model(width).to(device)
    loss = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(md.parameters(), lr=lr)
    return md, loss, opt


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    tot = 0
    totsum = 0
    cnta = 0
    cntb = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)  # 输入
            y = y.to(device)  # 答案
            z = model(x)  # 让模型去算x
            cnt, cnt2 = s.counts(z, y)  # z是模型的预测logits，y是正确答案target
            cnta += cnt
            cntb += cnt2
            totsum += y.numel()  # 总位数
            tot += len(y)  # 题数
        return cnta / totsum, cntb / tot


def roundtrip(model: nn.Module, path: Path, device: torch.device, width: int) -> nn.Module:
    """保存权重，按相同位宽重建网络，检查后再评估测试集。"""
    torch.save(model.state_dict(), path)
    restored = s.build_model(width).to(device)
    restored.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return restored.eval()


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


@torch.no_grad()
def test_by_chain(model, loader, pairs, width, device, path):
    """一次测试，先得到所有预测，再按链长分组。测试加载器保持原题顺序。"""
    model.eval()
    batches = [(model(x.to(device)).cpu(), y) for x, y in loader]
    z = torch.cat([v[0] for v in batches])
    target = torch.cat([v[1] for v in batches])
    chain = torch.tensor([longest_carry(*p) for p in pairs])
    prediction = ((z >= 0).long() @ (2 ** torch.arange(width + 1))).tolist()
    write_csv(
        path,
        ["a", "b", "answer", "predicted", "carry", "wrong_bits_msb_first"],
        (
            (a, b, a + b, v, c, format((a + b) ^ v, f"0{width + 1}b"))
            for (a, b), v, c in zip(pairs, prediction, chain.tolist())
            if v != a + b
        ),
    )
    scores = {}
    for c in range(width + 1):
        mask = chain == c
        n = int(mask.sum().item())
        bits, exact = s.counts(z[mask], target[mask])
        scores[c] = (n, bits, exact)
    return scores


def fit(name, parts, device, epochs, batch_size, lr, width, seed, root):
    """两次调用前重设同一模型种子，并各自新建 Adam。"""
    train_pairs, val_pairs, test_pairs = parts
    torch.manual_seed(seed)
    ld1 = make_loader(train_pairs, batch_size, True, width)
    ld2 = make_loader(val_pairs, batch_size, False, width)
    ld3 = make_loader(test_pairs, batch_size, False, width)
    model, lossfn, opt = setup(device, lr, width)
    history = []
    for i in range(epochs):
        loss = s.train_epoch(model, ld1, lossfn, opt, device)
        valsco, valprob = evaluate(model, ld2, device)
        history.append((i + 1, loss, valsco, valprob))
        print(
            f"{name:5} {i + 1}/{epochs} loss={loss:.5f} "
            f"val_bit={valsco:.2%} val_exact={valprob:.2%}",
            flush=True,
        )
    write_csv(
        root / f"{name}_history.csv", ["epoch", "train_loss", "val_bit", "val_exact"], history
    )
    saved = roundtrip(model, root / f"{name}.pt", device, width)
    x = next(iter(ld2))[0].to(device)
    with torch.no_grad():
        torch.testing.assert_close(saved(x), model(x))
    return test_by_chain(saved, ld3, test_pairs, width, device, root / f"{name}_errors.csv")


def report(root, scores, width, cutoff, mode, config, test):
    lines = [
        "# TinyAdd · 进位链实验",
        "",
        f"模式 {mode} ｜ 位宽 {width} ｜ 短链上限 {cutoff} ｜ 轮数 {config['epochs']}",
        f"数据种子 {config['seed']} ｜ 模型种子 {config['model_seed']} ｜ 设备 {config['device']}",
        "",
    ]
    if mode != "full":
        lines += ["**仅检查流程，小样本成绩不用于实验结论。**", ""]
    lines += [
        "测试集按链长分层。差值为 mixed 减 short 的整题正确率，单位为百分点。",
        "",
        "|链长|题数|short 逐位|mixed 逐位|short 整题|mixed 整题|差值|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    rows = []
    groups = [("short", range(cutoff + 1)), ("long", range(cutoff + 1, width))]
    groups += [(str(c), [c]) for c in range(width)]
    groups.append((f"edge={width}", [width]))
    print(f"short 统计 C=0～{cutoff}，long 统计 C={cutoff + 1}～{width - 1}，edge 单列固定答案题。")
    print("测试组    题数  short整题  mixed整题   差值(百分点)")
    for label, keys in groups:

        def totals(group):
            return tuple(sum(scores[group][c][i] for c in keys) for i in range(3))

        n, bs, es = totals("short")
        _, bm, em = totals("mixed")
        sb, mb = bs / (n * (width + 1)), bm / (n * (width + 1))
        se, me, gap = es / n, em / n, (em - es) * 100 / n
        rows.append((label, n, sb, mb, se, me, gap))
        print(f"{label:>5} {n:7} {se:10.2%} {me:10.2%} {gap:+10.2f}")
        lines.append(f"|{label}|{n}|{sb:.2%}|{mb:.2%}|{se:.2%}|{me:.2%}|{gap:+.2f}|")
    lines += [
        "",
        "## 每种链长的答案分布",
        "",
        "下表只描述测试集。若答案高度集中，模型可能靠猜常见答案得分。",
        "",
        "|链长|不同答案数|最常见的和|该答案占比|",
        "|---|---:|---:|---:|",
    ]
    for c in range(width + 1):
        sums = Counter(a + b for a, b in test if longest_carry(a, b) == c)
        value, count = sums.most_common(1)[0]
        lines.append(f"|{c}|{len(sums)}|{value}|{count / sum(sums.values()):.2%}|")
    lines += [
        "",
        "## 读表",
        "",
        "先看 short 模型在短链上的整题正确率，再比较两组在长链上的表现。",
        "测试集按人为配额抽取，分组成绩不代表均匀随机整数的准确率。差异还可能受各位取值分布影响。",
        "检查两份 errors.csv 中标为 1 的出错位，结合训练曲线记录一个发现和一个替代解释。",
    ]
    write_csv(
        root / "summary.csv",
        ["chain", "n", "short_bit", "mixed_bit", "short_exact", "mixed_exact", "gap_pp"],
        rows,
    )
    (root / "observations.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="TinyAdd 第二阶段。首次可直接运行 python fit.py --demo")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="内置固定样例，跳过未完成的函数")
    mode.add_argument("--quick", action="store_true", help="用你写的生成器小跑两轮")
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--cutoff", type=int, default=3)
    p.add_argument("--seed", type=int, default=42, help="出题种子")
    p.add_argument("--model-seed", type=int, default=42, help="初始化和洗牌种子")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 <= args.model_seed < 2**63:
        p.error("轮数和批大小须为正，模型种子取 0 到 2**63-1")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("当前解释器没有可用 CUDA，可以用 --device cpu")
    device = torch.device("cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 2))
    w, k = args.width, args.cutoff
    if not (8 <= w <= 16 and 0 <= k <= w - 2):
        p.error("需要 8 <= width <= 16 且 0 <= cutoff <= width-2")
    tag = "demo" if args.demo else ("quick" if args.quick else "full")
    small = tag != "full"
    if small:
        args.epochs, args.batch_size = 2, 64
        print("流程检查固定为 2 轮、每批 64 题。分数不作实验结论。")
    if args.demo:
        if (w, k, args.seed) != (12, 3, 42):
            p.error("demo 使用固定数据，参数为 width=12, cutoff=3, seed=42")
        parts = {name: [] for name in ("short", "mixed", "valid", "test")}
        with Path(__file__).with_name("demo.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                parts[r["group"]].append((int(r["a"]), int(r["b"])))
    else:
        print("正在出题并检查数据集……", flush=True)
        try:
            parts = make_splits(w, k, args.seed, quick=args.quick)
        except NotImplementedError as e:
            p.error(f"尚未实现 {e}。从 python check.py 1 开始，或先用 --demo 体验流程")
    hist = verify(parts, w, k, small)
    root = Path("runs") / f"{tag}_w{w}_k{k}_s{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    root.mkdir(parents=True, exist_ok=False)
    config = dict(
        vars(args),
        device=str(device),
        lr=0.001,
        torch_version=str(torch.__version__),
        samples={name: len(v) for name, v in parts.items()},
    )
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("设备", device, "题量", config["samples"], "输出目录", root, flush=True)
    write_csv(
        root / "pairs.csv",
        ["group", "a", "b", "carry"],
        ((g, a, b, longest_carry(a, b)) for g, rows in parts.items() for a, b in rows),
    )
    write_csv(
        root / "distribution.csv",
        ["group", *range(w + 1)],
        ((g, *(hist[g][i] for i in range(w + 1))) for g in parts),
    )
    scores = {}
    for name in ("short", "mixed"):
        scores[name] = fit(
            name,
            (parts[name], parts["valid"], parts["test"]),
            device,
            args.epochs,
            args.batch_size,
            0.001,
            w,
            args.model_seed,
            root,
        )
    report(root, scores, w, k, tag, config, parts["test"])
    print("报告", root / "observations.md")


if __name__ == "__main__":
    main()
