# TinyAdd ｜ 这两个文件怎样一起工作？

先在 VS Code 左右分屏打开 `student.py` 和 `fit.py`。打开终端，执行 `python lab_check.py`，让它指出下一步。完整顺序在 [README.md](README.md)。

## 一道 5 + 3 怎样走进模型

你在 `student.py` 写的 `make_example(5, 3)` 负责表达这道题。低位在前，5 的第 0 和第 2 位为 1，3 的第 0 和第 1 位为 1。答案 8 的第 3 位为 1。

```text
x 的前 8 项      [1,0,1,0,0,0,0,0]
x 的后 8 项      [1,1,0,0,0,0,0,0]
y 的全部 9 项    [0,0,0,1,0,0,0,0,0]
```

下一步轮到 `fit.py`。开头已有 `import student as s`，所以在 `AdditionDataset.__getitem__` 里可以直接写 `x, y = s.make_example(a, b)`。这条语句会执行你已经写过的函数。你接下来要做的是把两个列表各自变成一个张量。

| 数据走到哪一步 | 你写的代码 | 当前形状 |
|---|---|---|
| 一道题 | `student.py` 的 `make_example` | 两个列表，长度 16 和 9 |
| 按下标取题 | `fit.py` 的 `AdditionDataset` | 两个张量 [16] 和 [9] |
| 把 5+3、7+1 放进同一批 | `fit.py` 的 `make_loader` 返回的加载器 | 两个张量 [2,16] 和 [2,9] |
| 网络读题 | `student.py` 的 `build_model` 创建的网络 | 每题 9 个分数，[2,9] |
| 在训练集上学习 | `student.py` 的 `train_epoch` | 将原始分数和标签交给损失函数，得到标量，再反向传播 |
| 在验证集上判分 | `fit.py` 的 `evaluate` 调用 `s.counts` | 先统计每批两个整数，再汇总为两个比例 |

**标签该给谁？** 模型只接收 X。训练时损失函数同时接收分数和 Y。评估时计数函数同时接收分数和 Y。两条路径使用不同批次，只有训练会改参数。

## 读懂两层循环

`fit.py` 既是文件名，里面也有一个叫 `fit` 的函数。运行 `python fit.py` 时，写好的 `main()` 会先准备数据划分和设备，再调用你写的 `fit(...)`。

```text
fit                       一次完整实验
    make_loader           创建训练、验证、测试加载器
    setup                 创建同一套模型、损失函数和优化器
        s.build_model     定义网络结构
    每一轮
        s.train_epoch     训练整轮，每批更新一次
        evaluate          评估整轮，每批只统计
            s.counts      把一批预测转成两个正确数
    roundtrip             保存并恢复到新模型
    evaluate              对新模型测试一次
```

**写代码的顺序和运行时的顺序不同。** 从 `fit` 读起能理解全貌，实际落笔从被调用的小函数开始。等到最后写 `fit`，你需要调用的函数都已经测过了。

## 如果你刚写完 make_example

先看 `python lab_check.py` 是否通过输入与标签。通过后展开 [TRAIN.md](TRAIN.md) 的 A 节，先让以下三行能跑通。

```python
from fit import AdditionDataset

ds = AdditionDataset([(5, 3), (7, 1), (255, 1)])
print(len(ds), ds[0][0].shape, ds[0][1].shape)
```

应该看到 `3 torch.Size([16]) torch.Size([9])`。在这个例子里，`ds[0]` 是第一道题，后面那个 `[0]` 或 `[1]` 是在取输入或标签。然后再写 B，看批次维度是怎样出现的。
