"""以同一份 k=5 的第 50 轮状态为起点。每轮固定替换 n 个样本位，重复 20 轮。"""

import argparse
import time
import numpy as np
import torch
from design import WORK, N, DOSES, SEEDS
from train import model_and_opt, features, student


def adapt(seed, n, data):
    m, opt = model_and_opt(seed)
    state = torch.load(WORK / f"k5_{seed}.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(state["model"])
    opt.load_state_dict(state["adam"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    x, y = features(torch.tensor(np.r_[data["train5"], data["six"]], dtype=torch.long))
    g = torch.Generator().manual_seed(seed + 500)

    def batches():
        idx = torch.randperm(N, generator=g)
        slots = torch.randperm(N, generator=g)
        idx[slots[:n]] = torch.arange(N, N + n)
        for chunk in idx.split(256):
            yield x.index_select(0, chunk), y.index_select(0, chunk)

    for _ in range(20):
        loss = student.train_epoch(m, batches(), loss_fn, opt, torch.device("cpu"))
    torch.save(dict(model=m.state_dict(), seed=seed), WORK / f"d{n}_{seed}.pt")
    print("dose", n, seed, "loss", loss, time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    data = np.load(WORK / "sets.npz")
    for seed in args.seeds:
        for n in DOSES:
            adapt(seed, n, data)
