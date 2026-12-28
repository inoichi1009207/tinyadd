"""对照试验。把第二列传播位换成 11，只改变一个输入位。"""

import numpy as np
import torch
from design import WORK, SEEDS, chain, canonical
from evaluate import starts, answer, load_model, encode, predict, save, tally


def shorten(data):
    ids = data["all6"]
    s, unique = starts(ids, 6)
    # 这里原本是 01 或 10。补上那个 0，新的 11 开始一条五位链。
    twin = ids | ((4096 + 1) << (s + 1))
    keep = unique & ~np.isin(canonical(twin), canonical(data["train5"]))
    left, right, s = ids[keep], twin[keep], s[keep]
    assert np.all(chain(right) == 5)
    assert np.all((answer(left) ^ answer(right)) == (1 << (s + 1)))
    rows = []
    for seed in SEEDS:
        model = load_model("k5", seed)
        p6 = predict(model, encode(left))
        p5 = predict(model, encode(right))
        for j in (4, 5, 6):
            right_errors = tally(p5 ^ answer(right), s + j)
            left_errors = tally(p6 ^ answer(left), s + j)
            rows.append(
                dict(
                    seed=seed,
                    offset=j,
                    n=len(s),
                    C5_wrong=right_errors,
                    C6_wrong=left_errors,
                    prediction_changed=tally(p5 ^ p6, s + j),
                )
            )
    save(WORK / "shorten.csv", rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    shorten(np.load(WORK / "sets.npz"))
