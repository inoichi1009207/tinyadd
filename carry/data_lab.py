"""TinyAdd 第二阶段 · 只需补这个文件中的 4 个 TODO。先运行 python check.py 0。

数据流   propose → generate_pair → generate_dataset → make_splits → fit.py
一条题   (a, b)，例如 (31, 1)。没有题号、答案或链长。答案由 student.make_example 计算。
位宽 w   每个加数都满足 0 <= n < 2**w，允许前导零。
规则     从低位往高位扫。11 开一条新链，01/10 延长已有链，00 中断。
         7+1 的低三列是 11、10、10，C=3。7+7 的三列都是 11，C=1。
先在纸上试 width=5、carry=3、起点 i=1，再动手写。提示可见 GUIDE.md。
"""

from collections import Counter
from random import Random

from carry import Pair, Quotas, accept, check_quota, key, longest_carry, plan, validate


def propose(width: int, carry: int, rng: Random) -> Pair:
    """1 · 构造一道候选题。python check.py 1

    输入  width、carry 是 int，0 <= carry <= width。rng 是外部传入的随机数发生器。
    输出  两个 Python int 组成的元组。C=0 时保证没有进位，C>0 时保证最长链至少为 C。
    例子  width=5, carry=3 时 (14, 2) 合法。低位起第 1 列为 11，接下来是两列 10。
          (30, 2) 也可暂时接受，实际最长链为 4，第 2 题会处理。
    """
    validate(width, carry)
    # TODO 1。a,b 从 0 开始，按列填位。位编号为 0 到 width-1。
    # C=0 时每一列从 (0,0)、(0,1)、(1,0) 均匀选，不能出现 11。
    # C>0 时均匀选起点 i，让连续 C 列完全落在位宽内。
    # 第 i 列填 11，后 C-1 列各自独立均匀选 01 或 10。
    # 其余列独立均匀选四种位对。不要先把两侧封死，否则会改变抽样分布。
    # 把第 j 列的两个位 u,v 分别写入 a,b。可用 a |= u << j。
    raise NotImplementedError("1 propose")


def generate_pair(width: int, carry: int, rng: Random) -> Pair:
    """2 · 生成最长链恰为 carry 的一道题。python check.py 2

    输入  同第 1 题。切勿在循环中重设种子。
    输出  (a,b)。例子只约束性质，不要求随机生成指定数字。
    >>> a, b = generate_pair(12, 5, Random(42))
    >>> longest_carry(a, b)
    5
    >>> generate_pair(1, 1, Random(7))
    (1, 1)
    """
    validate(width, carry)
    # TODO 2。每次向 propose 要一个新候选，用已提供的 accept(a,b,carry,rng) 判断。
    # 接受就返回，否则重抽。即使 C 相同，accept 有时也会拒绝，原因见 GUIDE.md。
    # for 循环可以设 10_000 次上限，耗尽时抛 RuntimeError，避免写错后一直等。
    raise NotImplementedError("2 generate_pair")


def generate_dataset(width: int, quotas: Quotas, rng: Random, used: set[Pair]) -> list[Pair]:
    """3 · 按每种链长的配额出题。python check.py 3

    输入  quotas 是 dict[int,int]。{0: 3, 5: 2} 表示 3 道零进位题、2 道最长链为 5 的题。
          used 是外部给的集合，存着已占用的无序键。需要就地更新，后续出题会避开它们。
    输出  原始整数对列表。保留抽到的方向，不要把有序输入改成小数在前。
          模型只能看到加数。fit.py 会把列表包成 PyTorch Dataset。
    >>> occupied = {(1, 7)}
    >>> questions = generate_dataset(12, {0: 3, 5: 2}, Random(8), occupied)
    >>> len(questions), len(occupied)
    (5, 6)
    """
    check_quota(width, quotas, used)
    # TODO 3。循环 quotas.items() 中的 (链长, 道数)。
    # 每抽到一题，调用 key(a,b) 得到无序键。已出现过就重抽，不消耗配额。
    # 否则向 used 加键，向结果列表追加原顺序的 (a,b)。计数器按链长分别维护。
    # 最后用 rng.shuffle 打散结果，返回列表。shuffle 会就地修改，返回 None。
    # 可为每个链长设置抽取上限 max(10000, 100*n)，耗尽时报错提醒检查采样逻辑。
    raise NotImplementedError("3 generate_dataset")


def make_splits(width: int, cutoff: int, seed: int, quick: bool = False) -> dict[str, list[Pair]]:
    """4 · 组织两组实验。python check.py 4

    输入  位宽、短链上限、数据种子和小规模开关。由 plan 决定所有配额。
    输出  字典，键为 'short'、'mixed'、'valid'、'test'，值为题目列表。
    >>> parts = make_splits(12, 3, 42, quick=True)
    >>> [len(parts[k]) for k in ('short', 'mixed', 'valid', 'test')]
    [256, 256, 32, 52]
    """
    q = plan(width, cutoff, quick)
    rng = Random(seed)
    used: set[Pair] = set()
    # TODO 4。每次调用 generate_dataset 都传入同一个 rng 和 used。
    # 固定抽取顺序 valid → test → common → short_extra → long_extra，配额用 q[名称]。
    # short = common + short_extra，mixed = common + long_extra。
    # 两组共享 common 正是实验设计。独立的五个原始题库之间不能有任何重叠。
    # 最大链长 width 只出现在 test 中。用 + 创建新列表，别在 common 上连续 extend。最终只返回四个键。
    raise NotImplementedError("4 make_splits")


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
