"""训练前独立验收。即使没有运行 check.py，也检查每份题目。"""

from collections import Counter
from carry import key, plan


def reference(a: int, b: int) -> int:
    """逐列扫，与 carry.py 同时追踪所有起点的算法交叉核对。"""
    run = best = 0
    for j in range(max(a.bit_length(), b.bit_length())):
        col = ((a >> j) & 1) + ((b >> j) & 1)
        if col == 2:
            run = 1
        elif col == 0:
            run = 0
        elif run:
            run += 1
        best = max(best, run)
    return best


def require(condition, msg):
    if not condition:
        raise AssertionError(msg)


def valid_pair(p, width):
    require(
        type(p) is tuple and len(p) == 2 and all(type(x) is int and 0 <= x < 2**width for x in p),
        f"应为两个 {width} 位非负整数构成的元组，收到 {p!r}",
    )


def verify(parts, width, cutoff, quick):
    q = plan(width, cutoff, quick)
    expected = dict(
        short=Counter(q["common"]) + Counter(q["short_extra"]),
        mixed=Counter(q["common"]) + Counter(q["long_extra"]),
        valid=Counter(q["valid"]),
        test=Counter(q["test"]),
    )
    require(
        isinstance(parts, dict) and set(parts) == set(expected),
        "需要字典，键为 short、mixed、valid、test",
    )
    banks = {}
    for name, target in expected.items():
        rows = parts[name]
        require(type(rows) is list, f"{name} 应为列表")
        for p in rows:
            valid_pair(p, width)
        bank = {key(*p) for p in rows}
        require(len(bank) == len(rows), f"{name} 内部重复，检查交换加数的情况")
        hist = Counter(reference(*p) for p in rows)
        require(hist == target, f"{name} 链长配额错误，实际 {hist}，预期 {target}")
        banks[name] = bank
    for name in ("valid", "test"):
        for other in banks:
            if name != other:
                require(banks[name].isdisjoint(banks[other]), f"{name} 与 {other} 有重复题")
    shared = banks["short"] & banks["mixed"]
    require(
        Counter(reference(*p) for p in shared) == Counter(q["common"]),
        "两训练组的共同题库数量或链长错误",
    )
    require(
        len(set(parts["short"]) & set(parts["mixed"])) == len(shared),
        "共享题在两组中要保留相同的加数顺序",
    )
    return expected
