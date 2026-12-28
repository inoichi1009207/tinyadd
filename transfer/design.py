"""固定题池。12 位整数对编码为 (a << 12) | b。"""

from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
SEEDS = (42, 43, 44)
DOSES = (0, 1, 10, 100, 1000, 10000)
N = 49152
COUNTS = [
    531441,
    2497103,
    5016256,
    4259072,
    2400768,
    1156096,
    523264,
    229376,
    98304,
    40960,
    16384,
    6144,
    2048,
]


def reverse(ids):
    return ((ids & 4095) << 12) | (ids >> 12)


def canonical(ids):
    return np.minimum(ids, reverse(ids))


def chain(ids):
    a, b = ids >> 12, ids & 4095
    g, p = a & b, a ^ b
    c = np.zeros_like(ids, dtype=np.int8)
    for _ in range(12):
        c += g != 0
        g = (g << 1) & p
    return c


def quotas(k):
    # C=11 只有 3072 个无序对。其余各层平分剩下的配额。
    q = np.zeros(13, dtype=int)
    if k == 11:
        q[11] = 1472
    m = min(k + 1, 11)
    q[:m], extra = divmod(N - q[11], m)
    q[:extra] += 1
    return q


def build():
    WORK.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261228)
    original = ROOT.parent / "scale/data/pairs.csv"
    if not original.exists():
        raise SystemExit("请先运行 python scale/prepare.py")
    with original.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))

    def read(groups):
        return np.array(
            [(int(r["a"]) << 12) | int(r["b"]) for r in rows if r["group"] in groups],
            dtype=np.int32,
        )

    old = read(["short"])
    original_test = read(["test", "valid"])
    assert np.array_equal(np.bincount(chain(old), minlength=13), quotas(5))
    sizes = np.max([quotas(k) for k in range(12)], axis=0)
    sizes[6] = max(sizes[6], max(DOSES))
    values = np.arange(4096, dtype=np.int32)
    label = chain((values[:, None] << 12) | values[None, :])
    assert np.bincount(label.ravel()).tolist() == COUNTS
    excluded = np.zeros(4096**2, dtype=bool)
    excluded[canonical(np.r_[old, original_test])] = True
    pools = []
    out = {}
    for c in range(13):
        i, j = np.nonzero(np.triu(label == c))
        keys = ((i << 12) | j).astype(np.int32)
        prior = old[chain(old) == c]
        rng.shuffle(prior)
        remaining = keys[~excluded[keys]]
        new = rng.choice(remaining, size=int(sizes[c]) - len(prior), replace=False)
        new = np.where(rng.integers(2, size=len(new)), new, reverse(new))
        pool = np.r_[prior, new]
        pools.append(pool)
        used = np.zeros_like(excluded)
        used[canonical(pool)] = True
        free = keys[~used[keys]]
        if c <= 5:
            t = rng.choice(free, size=32768, replace=False)
            test = np.where(rng.integers(2, size=len(t)), t, reverse(t))
        else:
            test = np.r_[free, reverse(free)]
        assert not used[canonical(test)].any() and np.all(chain(test) == c)
        out[f"test{c}"] = test
        print(c, len(pool), len(test), flush=True)
    for k in range(12):
        train = np.concatenate([pool[:n] for pool, n in zip(pools, quotas(k))])
        rng.shuffle(train)
        if k == 5:
            train = old
        assert len(train) == len(np.unique(canonical(train))) == N
        assert np.array_equal(np.bincount(chain(train), minlength=13), quotas(k))
        out[f"train{k}"] = train
    out["six"] = pools[6]
    out["all6"] = np.r_[out["test6"], pools[6], reverse(pools[6])]
    assert len(np.unique(out["all6"])) == COUNTS[6]
    np.savez(WORK / "sets.npz", **out)


if __name__ == "__main__":
    build()
