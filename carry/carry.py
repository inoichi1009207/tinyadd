"""已提供的独立判题工具。只用标准库。链长包括产生进位的那一位。"""

from collections import Counter
from functools import lru_cache
from random import Random

Pair = tuple[int, int]
Quotas = dict[int, int]


def key(a: int, b: int) -> Pair:
    """去重用。两个加数调换后仍是同一道题。"""
    return min(a, b), max(a, b)


def chain_stats(a: int, b: int) -> tuple[int, int]:
    """返回最长链长度和达到该长度的链条数。无进位时返回 (0, 0)。

    11 自己产生新进位，01/10 只能延长已有的链，00 切断。
    同时追踪所有还在传播的起点。每轮剩余的 1 代表仍活跃的链。
    """
    starts, propagate = a & b, a ^ b
    length = number = 0
    while starts:
        length += 1
        number = starts.bit_count()
        starts = (starts << 1) & propagate
    return length, number


def longest_carry(a: int, b: int) -> int:
    return chain_stats(a, b)[0]


def accept(a: int, b: int, carry: int, rng: Random) -> bool:
    """配合第 1 题的均匀构造。若有 m 条并列最长链，该题有 m 个可选起点。
    以 1/m 概率接受，抵消重复命中的偏差。没有进位时无需校正。
    """
    peak, m = chain_stats(a, b)
    return peak == carry and (m <= 1 or rng.randrange(m) == 0)


@lru_cache(None)
def counts_by_chain(width: int) -> tuple[int, ...]:
    """数位 DP 统计每种链长有多少有序对。只计数，不枚举题目。"""
    states = Counter({(0, 0): 1})
    for _ in range(width):
        nxt = Counter()
        for (run, peak), n in states.items():
            for new, weight in ((0, 1), (1, 1), (run + 1 if run else 0, 2)):
                nxt[new, max(peak, new)] += n * weight
        states = nxt
    totals = [0] * (width + 1)
    for (_, peak), n in states.items():
        totals[peak] += n
    return tuple(totals)


def capacity(width: int, c: int) -> int:
    """无序题数。对角线中 (0,0) 的链长为 0，其余相同加数的链长为 1。"""
    diagonal = 1 if c == 0 else (2**width - 1 if c == 1 else 0)
    return (counts_by_chain(width)[c] + diagonal) // 2


def validate(width: int, c: int) -> None:
    if not 1 <= width <= 32 or not 0 <= c <= width:
        raise ValueError("需要 1 <= width <= 32 且 0 <= carry <= width")


def check_quota(width: int, quotas: Quotas, used: set[Pair]) -> None:
    """used 中存的是同一位宽的标准键。抽样前排除配额不可达的情况。"""
    taken = Counter(longest_carry(a, b) for a, b in used)
    for c, n in quotas.items():
        validate(width, c)
        left = capacity(width, c) - taken[c]
        if not 0 <= n <= left:
            raise ValueError(f"C={c} 需要 {n} 道，去重后只剩 {left} 道")


def plan(width: int, cutoff: int, quick: bool = False) -> dict[str, Quotas]:
    """提供每层要抽多少道的计划。实际出题由 data_lab.py 完成。
    默认 12 位时，两组各 32768 题，其中 24576 题相同。末端稀有层缩小配额。
    """
    if not 8 <= width <= 16 or not 0 <= cutoff <= width - 2:
        raise ValueError("实验支持 8～16 位，cutoff 应在 0 到 width-2 之间")
    short = range(cutoff + 1)
    long = range(cutoff + 1, width)  # C=width 的和固定为 2**width，仅作边界测试
    test = {c: min(4 if quick else 128, capacity(width, c) // 4) for c in range(width + 1)}
    valid = {c: min(8 if quick else 512, capacity(width, c) // 12) for c in short}
    # 给每层留足余量，减少重复抽题。长链优先均分，不足部分在其余层重分。
    limits = {c: (capacity(width, c) - test[c] - valid.get(c, 0)) // 2 for c in range(width + 1)}
    extra = min(
        16 if quick else 2048,
        min(limits[c] // 4 for c in short),
        sum(limits[c] for c in long) // len(short),
    )
    if not extra:
        raise ValueError("该分界下可用题太少，请减小 cutoff")
    add_long = {c: 0 for c in long}
    remain = extra * len(short)
    while remain:
        for c in long:
            if remain and add_long[c] < limits[c]:
                add_long[c] += 1
                remain -= 1
    return dict(
        valid=valid,
        test=test,
        common={c: 3 * extra for c in short},
        short_extra={c: extra for c in short},
        long_extra=add_long,
    )
