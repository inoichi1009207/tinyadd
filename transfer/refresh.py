"""固定反例、随机复习旧题。对照组复现 LOCALITY.md 的 ordinary 分支。"""

import argparse
import csv
from statistics import mean

import numpy as np
import torch

from design import ROOT, WORK, SEEDS
from evaluate import answer, encode, predict, save
from locality import datasets
from train import model_and_opt, features, student

ARMS = {"fixed50": 4096, "refresh50": 4096, "refresh75": 2048, "refresh87.5": 1024}
OUT = ROOT / "results"


def run(seed):
    pool, test, bit6, bit7 = datasets(np.load(WORK / "sets.npz"))
    on, _, _, old = pool
    inputs = {name: encode(ids) for name, ids in test.items()}
    # 固定抽题序列，和模型、批次的随机数分开。
    rng = np.random.default_rng(5026)
    review = [np.arange(len(old))] + [rng.permutation(len(old)) for _ in range(19)]
    rows = []
    for arm, n_new in ARMS.items():
        model, opt = model_and_opt(seed)
        state = torch.load(WORK / f"k5_{seed}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["adam"])
        g = torch.Generator().manual_seed(6100 + seed)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        seen = set()
        for epoch in range(20):
            selection = review[0 if arm == "fixed50" else epoch][: 8192 - n_new]
            seen.update(selection.tolist())
            ids = np.r_[on[:n_new], old[selection]]
            x, y = features(torch.tensor(ids, dtype=torch.long))
            batches = (
                (x.index_select(0, i), y.index_select(0, i))
                for i in torch.randperm(8192, generator=g).split(256)
            )
            student.train_epoch(model, batches, loss_fn, opt, torch.device("cpu"))
        model.eval()
        err = {k: predict(model, x) ^ answer(test[k]) for k, x in inputs.items()}
        row = dict(seed=seed, arm=arm, distinct_old=len(seen), new_per_epoch=n_new)
        for k in ("short", "c6", "c7"):
            row[k + "_n"] = len(err[k])
            row[k + "_ok"] = int((err[k] == 0).sum())
        for name, suffix, bit in [("pair6", "", bit6), ("pair7", "7", bit7)]:
            row[name + "_n"] = len(bit)
            row[name + "_ok"] = int(
                ((((err["on" + suffix] | err["off" + suffix]) >> bit) & 1) == 0).sum()
            )
        rows.append(row)
        print(row, flush=True)
        save(WORK / f"refresh_{seed}.csv", rows)


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def summarize():
    baseline = {
        int(r["seed"]): r for r in read(OUT / "locality_counts.csv") if r["arm"] == "ordinary"
    }
    rows = []
    for seed in SEEDS:
        group = read(WORK / f"refresh_{seed}.csv")
        assert [r["arm"] for r in group] == list(ARMS)
        for col, ref in [
            ("short_ok", "short_ok"),
            ("c6_ok", "c6_ok"),
            ("c7_ok", "c7_ok"),
            ("pair6_ok", "both_ok"),
            ("pair7_ok", "both7_ok"),
        ]:
            assert group[0][col] == baseline[seed][ref]
        rows.extend(group)
    summary = []
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        assert len(set(r["distinct_old"] for r in group)) == 1
        summary.append(
            dict(
                arm=arm,
                distinct_old=group[0]["distinct_old"],
                **{
                    col + "_pct": round(
                        mean(100 * int(r[col + "_ok"]) / int(r[col + "_n"]) for r in group), 4
                    )
                    for col in ("short", "c6", "c7", "pair6", "pair7")
                },
            )
        )
    save(OUT / "refresh_counts.csv", rows)
    save(OUT / "refresh.csv", summary)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.summarize:
        summarize()
    elif args.seed is not None:
        run(args.seed)
    else:
        for s in SEEDS:
            run(s)
        summarize()
