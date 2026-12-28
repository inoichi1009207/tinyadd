"""按链长统计整题、逐位和边界位置的正确数。所有分母都是输入对数。"""

import argparse
import csv
import numpy as np
import torch
from design import WORK, SEEDS, DOSES, chain, canonical
from train import features, student


def load_model(tag, seed):
    state = torch.load(WORK / f"{tag}_{seed}.pt", map_location="cpu", weights_only=True)
    assert state["seed"] == seed
    m = student.build_model(12)
    m.load_state_dict(state["model"])
    return m.eval()


@torch.no_grad()
def predict(m, x):
    powers = (1 << torch.arange(13)).float()
    return torch.cat(
        [((m(block) >= 0).float() * powers).sum(1).int() for block in x.split(4096)]
    ).numpy()


def encode(ids):
    return features(torch.tensor(ids, dtype=torch.long))[0]


def answer(ids):
    return (ids >> 12) + (ids & 4095)


def starts(ids, c):
    """最低的最长链起点 s。并列时也返回最低的 s。"""
    a, b = ids >> 12, ids & 4095
    g, p = a & b, a ^ b
    for _ in range(c - 1):
        g &= p >> (_ + 1)
    assert np.all(g != 0)
    return np.log2(g & -g).astype(np.int32), (g & (g - 1)) == 0


def tally(mask, bit):
    return int(((mask >> bit) & 1).sum())


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


class TestSuite:
    def __init__(self, data):
        self.groups = [data[f"test{c}"] for c in range(13)]
        self.inputs = [encode(ids) for ids in self.groups]
        self.aligned = {c: starts(self.groups[c], c)[0] for c in range(1, 13)}

    def measure(self, tag, seed):
        model = load_model(tag, seed)
        rows = []
        for c, (ids, x) in enumerate(zip(self.groups, self.inputs)):
            wrong = predict(model, x) ^ answer(ids)
            row = dict(
                model=tag,
                seed=seed,
                C=c,
                n=len(ids),
                exact=int((wrong == 0).sum()),
                wrong_bits=sum(tally(wrong, j) for j in range(13)),
            )
            if c:
                end = self.aligned[c] + c
                row.update(last_wrong=tally(wrong, end - 1), next_wrong=tally(wrong, end))
            else:
                row.update(last_wrong="", next_wrong="")
            rows.append(row)
        save(WORK / f"{tag}_{seed}.csv", rows)
        print(tag, seed, "C=6..9", *[row["exact"] for row in rows[6:10]], flush=True)


def probe(data, seed):
    """全体 C=6。干预只在唯一六位链且干预后未进训练集的题上进行。"""
    model = load_model("k5", seed)
    ids = data["all6"]
    s, unique = starts(ids, 6)
    pred = predict(model, encode(ids))
    truth = answer(ids)
    wrong = pred ^ truth
    assert not ((truth >> (s + 5)) & 1).any()
    assert ((truth >> (s + 6)) & 1).all()
    rows = []
    for i in [*range(7), "all"]:
        take = s == i if i != "all" else np.ones(len(ids), dtype=bool)
        rows.append(
            dict(
                seed=seed,
                start=i,
                n=int(take.sum()),
                exact=int((wrong[take] == 0).sum()),
                **{f"wrong_{j}": tally(wrong[take], s[take] + j) for j in range(7)},
            )
        )
    save(WORK / f"positions_{seed}.csv", rows)
    # 把起点处的 11 改成 00。更高的位对完全不动。
    off = ids ^ ((1 + 4096) << s)
    keep = unique & ~np.isin(canonical(off), canonical(data["train5"]))
    off = off[keep]
    assert np.all(chain(off) <= 5)
    s = s[keep]
    assert np.all((truth[keep] ^ answer(off)) == (126 << s))
    off_pred = predict(model, encode(off))
    p = pred[keep]
    mask = p ^ truth[keep]
    rows = []
    for j in range(1, 7):
        both_right = (((off_pred ^ answer(off)) | mask) >> (s + j)) & 1
        rows.append(
            dict(
                seed=seed,
                offset=j,
                n=len(off),
                off_wrong=tally(off_pred ^ answer(off), s + j),
                on_wrong=tally(mask, s + j),
                flipped=tally(off_pred ^ p, s + j),
                both_correct=int((both_right == 0).sum()),
            )
        )
    save(WORK / f"probe_{seed}.csv", rows)
    print("probe", seed, len(off), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    data = np.load(WORK / "sets.npz")
    suite = TestSuite(data)
    for seed in args.seeds:
        probe(data, seed)
        for tag in [f"k{k}" for k in range(12)] + [f"d{n}" for n in DOSES]:
            suite.measure(tag, seed)
