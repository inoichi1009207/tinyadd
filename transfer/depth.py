"""加深一层和加宽的对照。保留原始两层网络的洗牌顺序。"""

import argparse
import csv
from statistics import mean

import numpy as np
import torch
from design import ROOT, SEEDS, WORK
from evaluate import answer, encode, predict, save
from locality import datasets
from torch import nn
from train import features, model_and_opt, student

ARCHS = {"base": (2, 128), "deep": (3, 128), "wide": (2, 176), "narrow": (3, 94)}


def build(arch):
    depth, width = ARCHS[arch]
    layers = []
    for i in range(depth):
        layers.extend([nn.Linear(24 if i == 0 else width, width), nn.ReLU()])
    return nn.Sequential(*layers, nn.Linear(width, 13))


def train(seed, arch):
    # 先重建两层版初始化后的随机数状态，让出题顺序与原实验完全一致。
    model_and_opt(seed)
    shuffle_state = torch.get_rng_state()
    torch.manual_seed(seed)
    model = build(arch)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    torch.set_rng_state(shuffle_state)
    loss_fn = nn.BCEWithLogitsLoss()
    old = np.load(WORK / "sets.npz")["train5"]
    x, y = features(torch.tensor(old, dtype=torch.long))

    def batches():
        torch.empty((), dtype=torch.int64).random_()
        g = torch.Generator().manual_seed(
            int(torch.empty((), dtype=torch.int64).random_().item())
        )
        for idx in torch.randperm(len(x), generator=g).split(256):
            yield x.index_select(0, idx), y.index_select(0, idx)

    for epoch in range(50):
        loss = student.train_epoch(model, batches(), loss_fn, opt, torch.device("cpu"))
        torch.empty((), dtype=torch.int64).random_()
        if (epoch + 1) % 10 == 0:
            print(seed, arch, epoch + 1, loss, flush=True)
    torch.save(
        {"model": model.state_dict(), "adam": opt.state_dict(), "seed": seed},
        WORK / f"depth_{arch}_{seed}.pt",
    )


def review(model, opt, seed, pool):
    """复用 refresh75 课程，题目及顺序与原实验一致。"""
    on, _, _, old = pool
    rng = np.random.default_rng(5026)
    g = torch.Generator().manual_seed(6100 + seed)
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(20):
        selection = np.arange(len(old)) if epoch == 0 else rng.permutation(len(old))
        ids = np.r_[on[:2048], old[selection[:6144]]]
        x, y = features(torch.tensor(ids, dtype=torch.long))
        batches = (
            (x.index_select(0, i), y.index_select(0, i))
            for i in torch.randperm(8192, generator=g).split(256)
        )
        student.train_epoch(model, batches, loss_fn, opt, torch.device("cpu"))


def measure(seed):
    pool, test, bit6, bit7 = datasets(np.load(WORK / "sets.npz"))
    old = pool[-1]
    test["train5"] = old
    inputs = {k: encode(v) for k, v in test.items()}
    rows = []
    for arch in ARCHS:
        model = build(arch)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        state = torch.load(
            WORK / f"depth_{arch}_{seed}.pt", map_location="cpu", weights_only=True
        )
        assert state["seed"] == seed
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["adam"])
        for stage in ("initial", "refresh75"):
            if stage == "refresh75":
                review(model, opt, seed, pool)
            model.eval()
            err = {k: predict(model, x) ^ answer(test[k]) for k, x in inputs.items()}
            row = {
                "seed": seed,
                "arch": arch,
                "params": sum(p.numel() for p in model.parameters()),
                "stage": stage,
            }
            for k in ("train5", "short", "c6", "c7"):
                row[k + "_n"] = len(err[k])
                row[k + "_ok"] = int((err[k] == 0).sum())
            for name, suffix, bit in [("pair6", "", bit6), ("pair7", "7", bit7)]:
                row[name + "_n"] = len(bit)
                row[name + "_ok"] = int(
                    (
                        (((err["on" + suffix] | err["off" + suffix]) >> bit) & 1) == 0
                    ).sum()
                )
            print(row, flush=True)
            rows.append(row)
    save(WORK / f"depth_{seed}.csv", rows)


def summarize():
    rows = []
    for seed in SEEDS:
        with (WORK / f"depth_{seed}.csv").open(encoding="utf8") as f:
            group = list(csv.DictReader(f))
        assert all(int(r["seed"]) == seed for r in group)
        assert [(r["arch"], r["stage"]) for r in group] == [
            (a, s) for a in ARCHS for s in ("initial", "refresh75")
        ]
        rows.extend(group)
    summary = []
    for stage in ("initial", "refresh75"):
        for arch in ARCHS:
            group = [r for r in rows if r["arch"] == arch and r["stage"] == stage]
            result = {"stage": stage, "arch": arch, "params": group[0]["params"]}
            for key in ("train5", "short", "c6", "c7", "pair6", "pair7"):
                result[key + "_pct"] = round(
                    mean(100 * int(r[key + "_ok"]) / int(r[key + "_n"]) for r in group),
                    4,
                )
            summary.append(result)
    save(ROOT / "results/depth_counts.csv", rows)
    save(ROOT / "results/depth.csv", summary)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument(
        "--measure-only", action="store_true", help="复用本实验产生的第 50 轮检查点"
    )
    parser.add_argument("--summarize", action="store_true", help="只汇总三个种子的结果")
    args = parser.parse_args()
    if not args.summarize:
        for seed in SEEDS if args.seed is None else (args.seed,):
            if not args.measure_only:
                for arch in ARCHS:
                    train(seed, arch)
            measure(seed)
    if args.summarize or args.seed is None:
        summarize()
