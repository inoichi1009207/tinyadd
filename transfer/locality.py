"""只练六位链能否纠正局部规律？基于 transfer 已有的第 50 轮模型。"""

import argparse
import numpy as np
import torch

from design import ROOT, WORK, SEEDS, canonical, chain
from train import model_and_opt, features, student
from evaluate import starts, encode, predict, answer, save

SIZE = 4096
TEST = 65536
ARMS = ("initial", "only", "mistakes", "paired", "unpaired", "ordinary", "replay", "light", "old")


def twins(ids, forbidden, n, rng, length=6):
    """11 切换为 00。在相同的传播位上，正确输出必须相反。"""
    s, unique = starts(ids, length)
    other = ids ^ (4097 << s)
    keep = unique & ~np.isin(canonical(other), forbidden)
    k1, k2 = canonical(ids), canonical(other)
    seen = set()
    chosen = []
    for i in rng.permutation(np.flatnonzero(keep)):
        key1, key2 = int(k1[i]), int(k2[i])
        if key1 in seen or key2 in seen:
            continue
        chosen.append(i)
        seen.update((key1, key2))
        if len(chosen) == n:
            break
    assert len(chosen) == n
    on, off, s = ids[chosen], other[chosen], s[chosen]
    assert np.all(chain(on) == length) and np.all(chain(off) <= 5)
    assert np.all((answer(on) ^ answer(off)) == (((1 << (length + 1)) - 2) << s))
    bit = s + length - 1
    assert np.all(((answer(on) >> bit) & 1) == 0)
    assert np.all(((answer(off) >> bit) & 1) == 1)
    return on, off, bit


def datasets(data):
    rng = np.random.default_rng(240513)
    old = data["train5"]
    short = np.concatenate([data[f"test{c}"] for c in range(6)])
    on, off, bits = twins(data["six"], canonical(np.r_[old, short]), 2 * SIZE, rng)
    reserved = canonical(np.r_[old, on, off])
    test_on, test_off, test_bits = twins(data["test6"], reserved, TEST, rng)
    test = dict(short=short, c6=data["test6"], c7=data["test7"], on=test_on, off=test_off)
    assert not np.isin(canonical(np.concatenate(list(test.values()))), reserved).any()
    assert len(np.unique(canonical(np.r_[on, off]))) == 4 * SIZE
    # 额外检验再延长一位。模型从未用长度 7 的题更新权重。
    seven, off7, bit7 = twins(data["test7"], reserved, TEST, rng, length=7)
    assert not np.isin(canonical(np.r_[seven, off7]), reserved).any()
    test.update(on7=seven, off7=off7)
    return (on, off, bits, old), test, test_bits, bit7


def curricula(pool, m):
    on, off, bits, old = pool
    # 只在训练池里挖错题。所有分支从同一状态重新开始。
    errors = ((predict(m, encode(on)) ^ answer(on)) >> bits) & 1
    hard = on[errors == 1][:SIZE]
    assert len(hard) == SIZE
    base = on[:SIZE]
    return dict(
        initial=None,
        only=np.r_[base, base],
        mistakes=np.r_[hard, hard],
        paired=np.r_[base, off[:SIZE]],
        unpaired=np.r_[base, off[SIZE:]],
        ordinary=np.r_[base, old[:SIZE]],
        replay=np.r_[base[: SIZE // 2], off[: SIZE // 2], old[:SIZE]],
        light=np.r_[base[:512], off[:512], old[:7168]],
        old=old[:8192],
    )


def adapt(m, opt, ids, seed):
    assert len(ids) == 8192
    x, y = features(torch.tensor(ids, dtype=torch.long))
    g = torch.Generator().manual_seed(6100 + seed)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def batches():
        for idx in torch.randperm(len(x), generator=g).split(256):
            yield x.index_select(0, idx), y.index_select(0, idx)

    for _ in range(20):
        student.train_epoch(m, batches(), loss_fn, opt, torch.device("cpu"))
    m.eval()


def run(seed):
    data = np.load(WORK / "sets.npz")
    pool, test, offset, bit7 = datasets(data)
    inputs = {name: encode(ids) for name, ids in test.items()}
    checkpoint = torch.load(WORK / f"k5_{seed}.pt", map_location="cpu", weights_only=True)
    initial, _ = model_and_opt(seed)
    initial.load_state_dict(checkpoint["model"])
    plans = curricula(pool, initial.eval())
    rows = []
    for name, ids in plans.items():
        m, opt = model_and_opt(seed)
        m.load_state_dict(checkpoint["model"])
        if ids is not None:
            # Adam 的状态张量会原地更新，因此各组分别载入一份。
            state = torch.load(WORK / f"k5_{seed}.pt", map_location="cpu", weights_only=True)
            opt.load_state_dict(state["adam"])
            adapt(m, opt, ids, seed)
        m.eval()
        err = {k: predict(m, x) ^ answer(test[k]) for k, x in inputs.items()}
        a, b = [((err[k] >> offset) & 1) == 0 for k in ("on", "off")]
        a7, b7 = [((err[k] >> bit7) & 1) == 0 for k in ("on7", "off7")]
        row = dict(
            both7_ok=int((a7 & b7).sum()),
            on7_ok=int(a7.sum()),
            off7_ok=int(b7.sum()),
            seed=seed,
            arm=name,
            n_pairs=TEST,
            on_ok=int(a.sum()),
            off_ok=int(b.sum()),
            both_ok=int((a & b).sum()),
            always0=int((a & ~b).sum()),
            always1=int((~a & b).sum()),
        )
        for k in ("short", "c6", "c7"):
            row[k + "_n"] = len(err[k])
            row[k + "_ok"] = int((err[k] == 0).sum())
        rows.append(row)
        print(
            seed,
            name,
            *[
                round(v.mean() * 100, 2)
                for v in [a, b, a & b, err["short"] == 0, err["c6"] == 0, err["c7"] == 0]
            ],
            flush=True,
        )
        save(WORK / f"locality_{seed}.csv", rows)


def summarize():
    import csv
    from statistics import mean

    rows = []
    for seed in SEEDS:
        with (WORK / f"locality_{seed}.csv").open(encoding="utf8") as f:
            records = list(csv.DictReader(f))
        assert tuple(r["arm"] for r in records) == ARMS
        for r in records:
            assert 0 <= int(r["both7_ok"]) <= min(int(r["on7_ok"]), int(r["off7_ok"])) <= TEST
            assert int(r["on_ok"]) == int(r["both_ok"]) + int(r["always0"])
            assert int(r["off_ok"]) == int(r["both_ok"]) + int(r["always1"])
        rows.extend(records)
    summary = []
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        result = dict(arm=arm)
        for col in [
            "on_ok",
            "off_ok",
            "both_ok",
            "always0",
            "always1",
            "both7_ok",
            "on7_ok",
            "off7_ok",
            "short_ok",
            "c6_ok",
            "c7_ok",
        ]:
            denom = col[:-3] + "_n" if col in ("short_ok", "c6_ok", "c7_ok") else "n_pairs"
            result[col + "_pct"] = round(100 * mean(int(r[col]) / int(r[denom]) for r in group), 5)
        summary.append(result)
    save(ROOT / "results/locality_counts.csv", rows)
    save(ROOT / "results/locality.csv", summary)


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
        for seed in SEEDS:
            run(seed)
        summarize()
