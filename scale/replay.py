"""TinyAdd · 题量与训练步数对照。只需要 PyTorch。加 --exhaustive 时额外需要 NumPy。"""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import torch
from torch import nn
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carry"))
import student as s

ROOT = Path(__file__).resolve().parent
CPU = torch.device("cpu")


def read(name):
    rows = defaultdict(list)
    if not (ROOT / "data" / name).exists():
        raise SystemExit("请先运行同目录的 prepare.py 生成题库。")
    with (ROOT / "data" / name).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[row["group"]].append(tuple(int(row[k]) for k in ("a", "b", "carry")))
    return rows


def keys(rows):
    return {(min(a, b), max(a, b)) for a, b, _ in rows}


def pack(rows):
    a, b, c = torch.tensor(rows).T

    def bits(n, width):
        return ((n[:, None] >> torch.arange(width)) & 1).float()

    return torch.cat((bits(a, 12), bits(b, 12)), 1), bits(a + b, 13), c


def exhaustive_data():
    """枚举所有 12 位有序输入，保留 C>=6 的部分。训练 short 时从未出现这些题。"""
    import numpy as np

    a = np.arange(4096, dtype=np.int32)[:, None]
    b = a.T
    gen, prop = a & b, a ^ b
    c = np.zeros(gen.shape, dtype=np.int8)
    for _ in range(12):
        c += gen != 0
        gen = (gen << 1) & prop
    i, j = np.where(c >= 6)
    labels = c[i, j]
    assert np.bincount(labels)[6:].tolist() == [523264, 229376, 98304, 40960, 16384, 6144, 2048]
    return torch.from_numpy(i), torch.from_numpy(j), torch.from_numpy(labels).long()


@torch.no_grad()
def audit(model, data):
    a, b, cc = data
    count = torch.zeros(13, dtype=torch.long)
    for i in range(0, len(cc), 4096):
        block = torch.stack([a[i : i + 4096], b[i : i + 4096], cc[i : i + 4096]], 1)
        x, y, c = pack(block.tolist())
        exact = ((model(x) >= 0) == y).all(1)
        count += torch.bincount(c[exact], minlength=13)
    return count.tolist()[6:]


def train(group, rows, valid, test, seed, scale, extra_test):
    x, y, _ = pack(rows)
    vx, vy, _ = valid
    tx, ty, c = test
    torch.manual_seed(seed)
    model = s.build_model(12)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()

    def batches():
        # 和默认单进程 DataLoader 的 base_seed、RandomSampler 一样，每轮从全局 RNG 取两次。
        torch.empty((), dtype=torch.int64).random_()
        g = torch.Generator().manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
        for idx in torch.randperm(len(rows), generator=g).split(256):
            yield x.index_select(0, idx), y.index_select(0, idx)

    for ep in range(1, 100 // scale + 1):
        loss = s.train_epoch(model, batches(), loss_fn, opt, CPU)
        torch.empty((), dtype=torch.int64).random_()  # 验证集顺序迭代时的 base_seed
        if ep * scale not in (50, 100):
            continue
        model.eval()
        with torch.no_grad():
            ok = ((model(tx) >= 0) == ty).all(1)
            val = int(((model(vx) >= 0) == vy).all(1).sum())
            per_c = [int(ok[c == k].sum()) for k in range(13)]
            row = [
                group,
                seed,
                scale,
                ep,
                ep * scale * 192,
                round(loss, 5),
                val,
                sum(per_c[:6]),
                per_c[6],
                sum(per_c[7:12]),
                per_c[12],
                *per_c,
            ]
            print(*row[:11], flush=True)
            full = audit(model, extra_test) if extra_test is not None and group == "short" else []
            if full:
                print("C=6..12 全枚举答对数", full, flush=True)
            yield row, full


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--group", choices=["short", "mixed", "both"], default="short")
    p.add_argument("--exhaustive", action="store_true", help="加测 short 全部 C>=6 输入")
    args = p.parse_args()
    torch.set_num_threads(1)
    groups, extra = read("pairs.csv"), read("extra.csv")
    heldout = keys(groups["test"] + groups["valid"])
    valid, test = pack(groups["valid"]), pack(groups["test"])
    if args.exhaustive and args.group == "mixed":
        p.error("全枚举仅用于 short，请选择 short 或 both")
    extra_test = exhaustive_data() if args.exhaustive else None
    from datetime import datetime

    dest = ROOT / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    dest.mkdir()
    print("PyTorch", torch.__version__, dest, flush=True)
    with (
        (dest / "scores.csv").open("w", newline="") as f,
        (dest / "full.csv").open("w", newline="") as g,
    ):
        writer = csv.writer(f)
        writer.writerow(
            [
                "group",
                "seed",
                "scale",
                "epochs",
                "steps",
                "loss",
                "valid_ok",
                "short_ok",
                "six_ok",
                "seven_to_eleven_ok",
                "edge_ok",
            ]
            + [f"ok_{k}" for k in range(13)]
        )
        allwriter = csv.writer(g)
        allwriter.writerow(
            ["group", "seed", "scale", "epochs", "steps"] + [f"ok_{k}" for k in range(6, 13)]
        )
        for name in ["short", "mixed"] if args.group == "both" else [args.group]:
            base = groups[name]
            assert len(base) == len(extra[name]) == 49152
            assert Counter(r[2] for r in base) == Counter(r[2] for r in extra[name])
            assert len(keys(base + extra[name])) == 98304 and not (
                keys(base + extra[name]) & heldout
            )
            for seed in args.seeds:
                for scale in (1, 2):
                    rows = base if scale == 1 else base + extra[name]
                    for row, full in train(name, rows, valid, test, seed, scale, extra_test):
                        writer.writerow(row)
                        f.flush()
                        if full:
                            allwriter.writerow(row[:5] + full)
                            g.flush()


if __name__ == "__main__":
    main()
