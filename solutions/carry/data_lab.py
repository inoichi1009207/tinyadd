"""第二阶段参考解。每列的选择顺序也决定了给定种子对应的题目。"""

from collections import Counter
from carry import longest_carry
from random import Random

from carry import Pair, Quotas, accept, check_quota, key, plan, validate


def propose(width: int, carry: int, rng: Random) -> Pair:
    validate(width, carry)
    start = rng.randrange(width - carry + 1) if carry else -1
    a = b = 0
    for j in range(width):
        if not carry:
            u, v = rng.choice(((1, 0), (0, 1), (0, 0)))
        elif j == start:
            u, v = 1, 1
        elif start < j < start + carry:
            u, v = rng.choice(((1, 0), (0, 1)))
        else:
            u, v = rng.choice(((1, 0), (0, 1), (1, 1), (0, 0)))
        a |= u << j
        b |= v << j
    return a, b


def generate_pair(width: int, carry: int, rng: Random) -> Pair:
    validate(width, carry)
    for _ in range(10000):
        a, b = propose(width, carry, rng)
        if accept(a, b, carry, rng):
            return a, b
    raise RuntimeError(f"未抽到 C={carry} 的题，检查候选题分布或缩小位宽")


def generate_dataset(width: int, quotas: Quotas, rng: Random, used: set[Pair]) -> list[Pair]:
    check_quota(width, quotas, used)
    rows = []
    for carry, need in quotas.items():
        taken = 0
        for _ in range(max(10000, 100 * need)):
            if taken == need:
                break
            a, b = generate_pair(width, carry, rng)
            k = key(a, b)
            if k in used:
                continue
            used.add(k)
            rows.append((a, b))
            taken += 1
        if taken < need:
            raise RuntimeError(f"C={carry} 只抽到了 {taken}/{need} 道不同的题")
    rng.shuffle(rows)
    return rows


def make_splits(width: int, cutoff: int, seed: int, quick: bool = False) -> dict[str, list[Pair]]:
    quotas = plan(width, cutoff, quick)
    rng = Random(seed)
    used: set[Pair] = set()
    parts = {}
    for name, quota in quotas.items():
        parts[name] = generate_dataset(width, quota, rng, used)
    return {
        "valid": parts["valid"],
        "test": parts["test"],
        "short": parts["common"] + parts["short_extra"],
        "mixed": parts["common"] + parts["long_extra"],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="生成一道指定链长题，或预览实验题量")
    parser.add_argument("--pair", nargs=2, type=int, metavar=("WIDTH", "CARRY"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.pair:
        w, k = args.pair
        a, b = generate_pair(w, k, Random(args.seed))
        print(f"{a} + {b} = {a + b}   实际 C={longest_carry(a, b)}")
        print(f"{a:0{w}b} + {b:0{w}b} = {a + b:0{w + 1}b}   高位在左")
        raise SystemExit(0)
    for name, rows in make_splits(12, 3, args.seed, quick=True).items():
        hist = Counter(longest_carry(*pair) for pair in rows)
        print(name, len(rows), "前两题", rows[:2], "各链长的题数", dict(sorted(hist.items())))
