"""固定初始化、优化器、题量和训练步数。可按种子分别在 CPU 上运行。"""

import sys
import argparse
import time
import torch
import numpy as np
from design import ROOT, WORK, N, SEEDS

sys.path.insert(0, str(ROOT.parent / "carry"))
import student


def features(ids):
    a, b = ids >> 12, ids & 4095

    def bits(v, w):
        return ((v[:, None] >> torch.arange(w)) & 1).float()

    return torch.cat([bits(a, 12), bits(b, 12)], dim=1), bits(a + b, 13)


def model_and_opt(seed):
    torch.manual_seed(seed)
    m = student.build_model(12)
    return m, torch.optim.Adam(m.parameters(), lr=0.001)


def pretrain(seed, k, ids):
    m, opt = model_and_opt(seed)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    x, y = features(torch.tensor(ids, dtype=torch.long))

    def batches():
        # 沿用 scale/replay.py 的随机数消耗顺序。
        torch.empty((), dtype=torch.int64).random_()
        g = torch.Generator().manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
        for idx in torch.randperm(N, generator=g).split(256):
            yield x.index_select(0, idx), y.index_select(0, idx)

    for _ in range(50):
        loss = student.train_epoch(m, batches(), loss_fn, opt, torch.device("cpu"))
        torch.empty((), dtype=torch.int64).random_()
    torch.save(
        dict(model=m.state_dict(), adam=opt.state_dict(), seed=seed), WORK / f"k{k}_{seed}.pt"
    )
    print("k", k, seed, "loss", loss, time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--cutoffs", type=int, nargs="+", default=list(range(12)))
    args = p.parse_args()
    data = np.load(WORK / "sets.npz")
    for seed in args.seeds:
        for k in args.cutoffs:
            pretrain(seed, k, data[f"train{k}"])
