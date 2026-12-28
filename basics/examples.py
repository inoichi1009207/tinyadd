"""python examples.py 4 先看题；python examples.py 4 --mine 用自己的函数重做。"""

import argparse
import math

CASES = {
    1: """bits(13, 5) → [1, 0, 1, 1, 0]
    位权         1  2  4  8  16
    取舍         1  0  1  1   0
    检验         1 + 4 + 8 = 13。若写反顺序会得到 22。""",
    2: """x, y = make_example(5, 3)
    x[:8]  = [1, 0, 1, 0, 0, 0, 0, 0]     加数 5
    x[8:]  = [1, 1, 0, 0, 0, 0, 0, 0]     加数 3
    y      = [0, 0, 0, 1, 0, 0, 0, 0, 0]  和 8
    想一想，如果输入换成 255 和 1，y 的最后一项是多少？""",
    3: """m = build_model()，传入两道题，观察每一层
    形状依次为 [2,16] → [2,128] → [2,128] → [2,128] → [2,128] → [2,9]
    总参数 19,849。每道题各得到 9 个可正可负的分数。""",
    4: """一次真实参数更新的缩小版，调用一次 train_epoch 即可
    输入为三道 1+0，两个批次大小分别为 2 和 1。x 和 y 只有第 0 位为 1。
    网络只有一个无偏置 Linear(16,9)，初始权重全零。损失为 BCEWithLogitsLoss。
    这里用 SGD，学习率 0.9，便于手算。正式训练用外层传入的 Adam。

    批次  样本数   更新前 loss    更新前 w[0,0]   当前梯度    更新后 w[0,0]
     1      2       0.693147        0.000000      -0.055556      0.050000
     2      1       0.668460        0.050000      -0.054167      0.098750

    第一批的初始分数全是 0，所以概率全是 0.5。第 0 位目标为 1。
    这个权重的梯度为 (0.5 - 1) / 9。更新为 0 - 0.9 × (-1/18) = 0.05。
    返回 (2 × 0.693147 + 1 × 0.668460) / 3 ≈ 0.684918。
    验收看两件事：函数返回了什么？传进去的模型权重改变了几次？""",
    5: """counts(z, y) → (16, 1)，具体张量见 student.py 的第 05 题
    阈值化      1 0 1 0 0 0 0 0 0     1 1 1 0 0 0 0 0 0
    真实标签    1 0 1 0 0 0 0 0 0     0 1 0 0 0 0 0 0 0
    正确位数          9                      7
    九位全对          是                     否
    合计 16 位、1 题。第一个 logit 为零，记作 1。""",
    6: """longest_carry(7, 1) → 3
    从最低位起   11  10  10  00  00  00  00  00
    当前长度      1   2   3   0   0   0   0   0
    历史最大      1   2   3   3   3   3   3   3
    对照 4+4，和也等于 8，却只需要长度为 1 的链。""",
}


def trace_epoch(s, torch):
    nn = torch.nn
    data = torch.utils.data
    x, y = torch.zeros(3, 16), torch.zeros(3, 9)
    x[:, 0] = y[:, 0] = 1
    dl = data.DataLoader(data.TensorDataset(x, y), batch_size=2, shuffle=False)
    m = nn.Linear(16, 9, bias=False)
    nn.init.zeros_(m.weight)
    m.eval()
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.SGD(m.parameters(), lr=0.9)
    losses, steps = [], []

    def see_loss(module, inputs, result):
        losses.append(result.item())
        print(f"  第 {len(losses)} 次算损失   B={len(inputs[0])}   loss={result.item():.6f}")

    def see_step(optim, args, kwargs):
        w = m.weight[0, 0].item()
        steps.append(w)
        g = m.weight.grad
        grad = "None" if g is None else f"{g[0, 0].item():.6f}"
        print(f"  第 {len(steps)} 次更新     grad={grad}   更新后 w[0,0]={w:.6f}")

    loss_fn.register_forward_hook(see_loss)
    opt.register_step_post_hook(see_step)
    result = s.train_epoch(m, dl, loss_fn, opt, torch.device("cpu"))
    print("  实际返回", result)
    if not m.training:
        print("  提示：进入训练模式需要调用 model.train()。")
    if len(steps) != 2 or len(losses) != 2:
        print("  提示：这一轮有两批。检查 return 缩进、损失函数和 step() 的调用位置。")
        return False
    if not math.isclose(steps[0], 0.05, abs_tol=2e-6):
        print("  提示：第一步已经偏离，检查是否把原始分数交给了传入的 loss_fn。")
        return False
    if not math.isclose(steps[1], 0.09875026, abs_tol=2e-6):
        print("  提示：第二步才偏离，检查梯度有没有在每批反向传播前清掉。")
        return False
    if type(result) is not float or not math.isclose(result, 0.684918, abs_tol=2e-6):
        print("  提示：模型更新正确。再看批大小加权、.item() 和返回值类型。")
        return False
    return m.training and all(
        math.isclose(v, t, abs_tol=2e-6) for v, t in zip(losses, [0.69314718, 0.66845965])
    )


def mine(i):
    import student as s
    import torch

    if i == 1:
        a = s.bits(13, 5)
        print("  得到", a)
        return a == [1, 0, 1, 1, 0]
    if i == 2:
        x, y = s.make_example(5, 3)
        print("  前八位", x[:8], " 后八位", x[8:], " 标签", y)
        return x == [1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0] and y == [
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            0,
        ]
    if i == 3:
        m = s.build_model()
        t = torch.zeros(2, 16)
        dims = []
        with torch.no_grad():
            for layer in m:
                t = layer(t)
                dims.append(tuple(t.shape))
                print(f"  {str(layer):50} {list(t.shape)}")
        n = sum(p.numel() for p in m.parameters())
        print("  参数量", n)
        return n == 19849 and dims == [(2, 128)] * 4 + [(2, 9)]
    if i == 4:
        return trace_epoch(s, torch)
    if i == 5:
        z = torch.tensor(
            [
                [0.0, -1.0, 2.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
                [1.0, 2.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
            ]
        )
        y = torch.tensor(
            [
                [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        a = s.counts(z, y)
        print("  得到", a)
        return a == (16, 1)
    a = [s.longest_carry(*pair) for pair in [(7, 1), (4, 4), (255, 255)]]
    print("  7+1、4+4、255+255 的链长分别为", a)
    return a == [3, 1, 1]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", nargs="?", type=int, choices=range(1, 7))
    p.add_argument("--mine", action="store_true", help="用自己的函数重做样例")
    args = p.parse_args()
    ok = True
    for i in [args.task] if args.task else CASES:
        print(f"\n第 {i} 题 / {CASES[i]}")
        if args.mine:
            print("你的函数实际运行结果")
            try:
                match = mine(i)
            except NotImplementedError as e:
                print("  待补", e)
                match = False
            print("  样例通过" if match else "  暂未通过")
            ok = ok and match
    if not args.mine:
        print("\n填好后加 --mine 运行你的版本。样例通过后，再用 python lab_check.py 检查训练流程。")
    raise SystemExit(0 if ok else 1)
