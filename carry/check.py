"""只检查出题，不需要 torch。python check.py 1 或 python check.py。"""

import csv
from collections import Counter
from pathlib import Path
from random import Random
import subprocess
import sys
import traceback

import data_lab as d
from audit import reference, require, valid_pair, verify
from carry import capacity, counts_by_chain, key, longest_carry


def check0():
    for w in range(1, 9):
        hist = Counter()
        bins = Counter()
        for a in range(1 << w):
            for b in range(1 << w):
                c = reference(a, b)
                require(c == longest_carry(a, b), f"链长判定不一致 {a, b}")
                hist[c] += 1
                if a <= b:
                    bins[c] += 1
        require(tuple(hist[i] for i in range(w + 1)) == counts_by_chain(w), "总题数不符")
        require(all(bins[i] == capacity(w, i) for i in range(w + 1)), "去重容量不符")
    parts = {k: [] for k in ("short", "mixed", "valid", "test")}
    with Path(__file__).with_name("demo.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            parts[r["group"]].append((int(r["a"]), int(r["b"])))
    verify(parts, 12, 3, True)


def sample(fn, exact):
    rng = Random(23)
    for w in (1, 4, 8, 12, 16):
        for k in range(w + 1):
            for _ in range(12):
                p = fn(w, k, rng)
                valid_pair(p, w)
                c = reference(*p)
                ok = (c == k) if exact or k == 0 else (c >= k)
                require(ok, f"w={w}, 目标 C={k}, 得到 {p}, 实际 C={c}。检查起点、传播和边界")

    def draw(seed):
        r = Random(seed)
        return [fn(12, 5, r) for _ in range(60)]

    first = draw(14)
    require(first == draw(14), "相同种子不能复现，使用传入的 rng")
    require(first != draw(17) and len(set(first)) > 10, "随机性不足，不要在函数里固定种子")
    require({a < b for a, b in first} == {False, True}, "请保留两种加数顺序")


def check1():
    sample(d.propose, False)
    # C=0 只有三种合法列。C=2 至少出现一次 11 后接 01 或 10。
    rng = Random(9)
    require(len({d.propose(1, 0, rng) for _ in range(100)}) == 3, "无进位时允许 00、01、10")
    starts = Counter()
    for _ in range(1200):
        a, b = d.propose(5, 3, rng)
        found = [j for j in range(3) if (a & b) >> j & 1 and ((a ^ b) >> (j + 1)) & 3 == 3]
        require(len(found) == 1, "5 位放 3 列时应恰有一个候选起点")
        starts[found[0]] += 1
    require(all(280 <= starts[j] <= 520 for j in range(3)), f"起点不够均匀 {starts}，注意右端点")


def check2():
    sample(d.generate_pair, True)
    r = Random(42)
    # w=3, c=1 时，某些输入会有多条并列最长链，检查是否有明显重复采样偏差。
    freq = Counter(d.generate_pair(3, 1, r) for _ in range(12000))
    expected = counts_by_chain(3)[1]
    require(len(freq) == expected, f"3 位 C=1 应覆盖 {expected} 种有序输入，实际 {len(freq)}")
    require(
        max(freq.values()) < 1.45 * 12000 / expected
        and min(freq.values()) > 0.55 * 12000 / expected,
        "短链抽样有明显偏差，请检查第 1 题的自由列与第 2 题的 accept",
    )


def check3():
    q = {0: 5, 2: 0, 4: 17, 8: 25}

    def draw(seed):
        used = {key(255, 1), key(1, 15)}
        original = used.copy()
        rows = d.generate_dataset(8, q.copy(), Random(seed), used)
        require(type(rows) is list, "返回原始题目列表，shuffle 的返回值是 None")
        for p in rows:
            valid_pair(p, 8)
        require(Counter(reference(*p) for p in rows) == Counter(q), "各链长没有按配额抽满")
        keys = {key(*p) for p in rows}
        require(len(keys) == len(rows) and not original & keys, "重复题或交换加数后重复")
        require(used == original | keys, "要就地更新外部的 used 集合")
        require(any(a > b for a, b in rows), "key 只做去重，原题保留抽到的加数顺序")
        return rows

    require(draw(7) == draw(7) and draw(7) != draw(8), "检查随机种子")
    require(d.generate_dataset(8, {}, Random(1), set()) == [], "空配额应返回空列表")
    try:
        d.generate_dataset(8, {8: 65}, Random(1), set())
    except ValueError:
        return
    raise AssertionError("8 位 C=8 只有 64 道无序题，应在循环前报 ValueError")


def check4():
    for w, k in [(8, 2), (12, 3), (12, 5), (16, 3)]:
        parts = d.make_splits(w, k, 42, quick=True)
        verify(parts, w, k, True)
        require(parts == d.make_splits(w, k, 42, quick=True), "同一个种子应复现题目和顺序")
        require(parts != d.make_splits(w, k, 43, quick=True), "seed 没有生效")
    verify(d.make_splits(12, 3, 42), 12, 3, False)


TESTS = [check0, check1, check2, check3, check4]
NAMES = ["内置判题器与演示数据", "候选题", "精确链长", "配额和去重", "两组实验划分"]

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        i = int(sys.argv[2])
        try:
            TESTS[i]()
        except NotImplementedError as e:
            sys.exit(f"待完成 {e}，请打开 data_lab.py")
        except AssertionError as e:
            sys.exit(f"第 {i} 项未通过。{e}")
        except Exception:
            traceback.print_exc()
            sys.exit(1)
        print(f"[{i}] PASS  {NAMES[i]}")
    else:
        if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] not in list("01234")):
            sys.exit("用法 python check.py [0-4]")
        for i in [int(sys.argv[1])] if len(sys.argv) == 2 else range(5):
            try:
                code = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--one", str(i)],
                    timeout=90 if i == 4 else 20,
                ).returncode
            except subprocess.TimeoutExpired:
                sys.exit(f"第 {i} 项超时。检查是否反复重设种子、配额未减少或候选总被拒绝。")
            if code:
                sys.exit(code)
        if len(sys.argv) == 1:
            print("全部通过。下一步可以运行 python fit.py --quick")
