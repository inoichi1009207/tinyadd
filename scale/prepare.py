"""重建题量对照实验用的 12 位题库。仅依赖标准库和本仓库的进位链工具。"""

import csv
from collections import Counter
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent / "solutions" / "carry"), str(ROOT.parent / "carry")]
from audit import verify
from carry import key, longest_carry, accept, check_quota
from data_lab import make_splits


def supplement(group, base, reserved):
    """每组独立补充 49152 道新题。沿用原实验的抽样顺序。"""
    rng = Random(888)
    used = reserved.copy()
    quota = Counter(longest_carry(a, b) for a, b in base)
    check_quota(12, quota, used)
    new = []
    if group == "short":
        # 短链足够常见，可以直接从全空间抽题并按配额筛选。
        for _ in range(100 * len(base)):
            pair = rng.getrandbits(12), rng.getrandbits(12)
            c = longest_carry(*pair)
            if quota[c] and key(*pair) not in used:
                used.add(key(*pair))
                new.append(pair)
                quota[c] -= 1
                if len(new) == len(base):
                    break
    else:
        # 长链稀有。原扩充实验的自由列按两次独立抽样生成。
        for c, n in quota.items():
            for _ in range(max(10000, 100 * n)):
                a, b = draw_candidate(c, rng)
                if not accept(a, b, c, rng) or key(a, b) in used:
                    continue
                used.add(key(a, b))
                new.append((a, b))
                quota[c] -= 1
                if not quota[c]:
                    break
        rng.shuffle(new)
    if any(quota.values()):
        raise RuntimeError(f"还有配额未填满 {quota}")
    return new


def draw_candidate(c, rng):
    start = rng.randrange(13 - c) if c else -1
    a = b = 0
    for j in range(12):
        if not c:
            u, v = rng.choice(((0, 0), (0, 1), (1, 0)))
        elif j == start:
            u, v = 1, 1
        elif start < j < start + c:
            u, v = rng.choice(((0, 1), (1, 0)))
        else:
            u, v = rng.randrange(2), rng.randrange(2)
        a |= u << j
        b |= v << j
    return a, b


def write(path, groups):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "a", "b", "carry"])
        for name, pairs in groups.items():
            writer.writerows((name, a, b, longest_carry(a, b)) for a, b in pairs)


def main():
    base = make_splits(12, 5, 42)
    verify(base, 12, 5, False)
    reserved = {key(*p) for rows in base.values() for p in rows}
    extra = {g: supplement(g, base[g], reserved) for g in ("short", "mixed")}
    dest = ROOT / "data"
    dest.mkdir(exist_ok=True)
    write(dest / "pairs.csv", base)
    write(dest / "extra.csv", extra)
    print(f"题库已生成 {dest}。两组各有 49152 道原题和 49152 道新题。")


if __name__ == "__main__":
    main()
