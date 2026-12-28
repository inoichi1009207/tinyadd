"""划分所有 8 位无符号整数对。交换加数仍然属于同一个集合。"""

import random

Pairs = list[tuple[int, int]]


def split(seed: int) -> tuple[Pairs, Pairs, Pairs]:
    # 同一无序对只分一次，再把它的两种顺序放回同一组。
    keys = [(a, b) for a in range(256) for b in range(a, 256)]
    random.Random(seed).shuffle(keys)
    i, j = int(0.8 * len(keys)), int(0.9 * len(keys))

    def expand(part):
        return [(u, v) for a, b in part for u, v in ([(a, b)] if a == b else [(a, b), (b, a)])]

    return expand(keys[:i]), expand(keys[i:j]), expand(keys[j:])
