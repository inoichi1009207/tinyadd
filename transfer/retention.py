"""重放追加训练，记录同一套短链题的变化。运行方法见 LOCALITY.md。"""

import argparse
import csv
from statistics import mean

import numpy as np
import torch

from design import ROOT, WORK, SEEDS
from evaluate import answer, encode, predict, save
from locality import datasets, curricula
from train import features, model_and_opt

STEPS = (0, 1, 4, 16, 32, 128, 640)
ARMS = ("only", "paired", "ordinary", "paired_slow")


def propagation_window(ids):
    # 任何位置有连续五列 01/10 即命中，不要求起点一定有进位。
    xor = (ids >> 12) ^ (ids & 4095)
    return (xor & (xor >> 1) & (xor >> 2) & (xor >> 3) & (xor >> 4)) != 0


def run(seed):
    torch.set_num_threads(1)
    pool, test, offset, _ = datasets(np.load(WORK / "sets.npz"))
    checkpoint = WORK / f"k5_{seed}.pt"
    model, _ = model_and_opt(seed)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    plans = curricula(pool, model.eval())
    samples = {k: encode(test[k]) for k in ("short", "on", "off")}
    pattern = propagation_window(test["short"])
    popcount = np.array([i.bit_count() for i in range(8192)])
    original = predict(model, samples["short"]) == answer(test["short"])
    rows = []

    def measure(m, arm, step):
        m.eval()
        masks = {k: predict(m, x) ^ answer(test[k]) for k, x in samples.items()}
        errors = popcount[masks["short"]]
        hit = errors == 0
        pair_ok = (((masks["on"] | masks["off"]) >> offset) & 1) == 0
        rows.append(
            dict(
                seed=seed,
                arm=arm,
                step=step,
                short_n=len(hit),
                short_ok=int(hit.sum()),
                bit_errors=int(errors.sum()),
                one_error=int((errors == 1).sum()),
                lost=int((original & ~hit).sum()),
                gained=int((~original & hit).sum()),
                no_window_n=int((~pattern).sum()),
                no_window_ok=int(hit[~pattern].sum()),
                pairs=len(pair_ok),
                both_ok=int(pair_ok.sum()),
            )
        )
        print(
            seed, arm, step, round(100 * hit.mean(), 2), round(100 * pair_ok.mean(), 2), flush=True
        )
        m.train()

    for arm in ARMS:
        ids = plans["paired" if arm == "paired_slow" else arm]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        m, opt = model_and_opt(seed)
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["adam"])
        if arm == "paired_slow":
            for group in opt.param_groups:
                group["lr"] = 0.0001
        x, y = features(torch.tensor(ids, dtype=torch.long))
        g = torch.Generator().manual_seed(6100 + seed)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        step = 0
        measure(m, arm, step)
        for _ in range(20):
            for idx in torch.randperm(len(x), generator=g).split(256):
                opt.zero_grad()
                loss = loss_fn(m(x.index_select(0, idx)), y.index_select(0, idx))
                loss.backward()
                opt.step()
                step += 1
                if step in STEPS:
                    measure(m, arm, step)
        save(WORK / f"retention_{seed}.csv", rows)


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize():
    out = ROOT / "results"
    baseline = {(r["arm"], int(r["seed"])): r for r in read(out / "locality_counts.csv")}
    rows = [r for s in SEEDS for r in read(WORK / f"retention_{s}.csv")]
    for r in rows:
        ref = baseline["initial", int(r["seed"])]
        assert int(r["short_ok"]) == int(ref["short_ok"]) - int(r["lost"]) + int(r["gained"])
        if int(r["step"]) == 640 and r["arm"] != "paired_slow":
            prior = baseline[r["arm"], int(r["seed"])]
            assert all(r[k] == prior[k] for k in ("short_ok", "both_ok"))
    summary = []
    for arm in ARMS:
        for step in STEPS:
            group = [r for r in rows if r["arm"] == arm and int(r["step"]) == step]
            assert [int(r["seed"]) for r in group] == list(SEEDS)

            def pct(field, denom="short_n", width=1):
                return round(100 * mean(int(r[field]) / (int(r[denom]) * width) for r in group), 4)

            summary.append(
                dict(
                    arm=arm,
                    step=step,
                    short_exact_pct=pct("short_ok"),
                    short_bit_pct=round(100 - pct("bit_errors", width=13), 4),
                    one_error_pct=pct("one_error"),
                    lost_pct=pct("lost"),
                    gained_pct=pct("gained"),
                    no_window_pct=pct("no_window_ok", "no_window_n"),
                    pair_pct=pct("both_ok", "pairs"),
                )
            )
    save(out / "retention_counts.csv", rows)
    save(out / "retention.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    elif args.seed is not None:
        run(args.seed)
    else:
        for s in SEEDS:
            run(s)
        summarize()
