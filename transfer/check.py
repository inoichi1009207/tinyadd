"""无需训练即可验证题库、探针对照、矩阵与原始计数。"""

import csv
import sys
from statistics import mean
import numpy as np
from design import SEEDS, DOSES, WORK, ROOT, N, COUNTS, canonical, chain, quotas, reverse

sys.path.insert(0, str(ROOT.parent / "carry"))
from audit import reference


def read(name):
    with (ROOT / "results" / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def validate():
    data = np.load(WORK / "sets.npz")
    test_keys = np.zeros(1 << 24, dtype=bool)
    for c in range(13):
        t = data[f"test{c}"]
        assert len(t) == len(np.unique(t)) and np.all(chain(t) == c)
        assert len(t) >= 2048 and t.min() >= 0 and t.max() < 1 << 24
        test_keys[canonical(t)] = True
        # 逐列算法独立核验。上半部分测试含交换顺序。
        assert all(reference(int(p >> 12), int(p & 4095)) == c for p in t)
    for k in range(12):
        tr = data[f"train{k}"]
        assert len(np.unique(canonical(tr))) == len(tr) == N
        assert not test_keys[canonical(tr)].any()
        assert np.array_equal(np.bincount(chain(tr), minlength=13), quotas(k))
    six = data["six"]
    assert len(np.unique(canonical(six))) == max(DOSES)
    assert not test_keys[canonical(six)].any() and np.all(chain(six) == 6)
    assert len(np.unique(data["all6"])) == len(data["all6"]) == COUNTS[6]
    assert np.all(chain(data["all6"]) == 6)
    assert np.array_equal(data["all6"], np.r_[data["test6"], six, reverse(six)])
    scores = {}
    for r in read("counts.csv"):
        c, seed, n, ok = map(int, (r["C"], r["seed"], r["n"], r["exact"]))
        assert n == len(data[f"test{c}"]) and 0 <= ok <= n
        assert n - ok <= int(r["wrong_bits"]) <= 13 * (n - ok)
        scores[r["model"], seed, c] = ok / n
    assert len(scores) == (12 + len(DOSES)) * len(SEEDS) * 13
    for fname, col, prefix in [("matrix.csv", "cutoff", "k"), ("dose.csv", "new_C6", "d")]:
        for row in read(fname):
            for c in range(13):
                actual = 100 * mean(scores[prefix + row[col], seed, c] for seed in SEEDS)
                assert abs(actual - float(row[f"C{c}"])) < 1e-6
    for r in read("probe.csv"):
        a, b, d = (int(r[k]) for k in ("off_wrong", "on_wrong", "flipped"))
        # 真值翻转时，预测翻转恰好意味着两侧都对或两侧都错。
        n, both = int(r["n"]), int(r["both_correct"])
        assert abs(a - b) <= n - d <= a + b
        assert d == 2 * both + a + b - n
    for r in read("shorten.csv"):
        a, b, d = (int(r[k]) for k in ("C5_wrong", "C6_wrong", "prediction_changed"))
        assert abs(a - b) <= d <= a + b
    print("PASS  划分、链长、去重、整题正确率和干预统计")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("请去掉 -O 参数")
    validate()
