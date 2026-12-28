# TinyAdd · 一个 MLP 能学会 A+B 吗？

`4 + 4` 和 `7 + 1` 的答案都是 8。写成二进制，前者只需要产生一次进位，后者要让进位连续穿过三列。如果训练时只见过短进位链，网络还能算对 `127 + 1` 吗？

如果你刚学完 [PyTorch Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)，想试试离开教程能不能独立完成一次训练，可以从这道加法题开始。题目和标准答案在本地生成，CPU 就能完成练习。

## 先跑起来

建议用 Python 3.12。已经安装 PyTorch 的同学可以跳过安装命令。也可以直接下载仓库 ZIP，解压后在根目录打开终端。

```bash
git clone https://github.com/inoichi1009207/tinyadd.git
cd tinyadd
python -m pip install -r requirements.txt
python env_check.py
python reference.py basics --quick --device cpu
```

看到 `cpu PASS` 就能继续。最后一条命令用参考实现训练两轮，保存权重，再用重建的模型测试。看终端最后的 `test_bit`、`test_exact` 和输出目录。快速模式只有 257 道训练题，整题正确率为零也可能是正常的。

## 现在轮到你写

| 阶段 | 动手做什么 | 完成标志 |
| --- | --- | --- |
| [01 · 训练一个加法器](basics/README.md) | 补全 13 个函数或方法，从 Dataset、DataLoader 到反向传播、验证和存盘 | 自测全部通过，得到模型、训练记录和两项测试准确率 |
| [02 · 把进位链拉长](carry/README.md) | 写 4 个出题函数，控制最长进位链，比较两个训练集 | 能按链长读懂报告，并挑出一道具体的错题解释 |
| [03 · 多做新题还是多练几轮](scale/README.md) | 复跑对照实验，固定更新次数，比较不同题量 | 能区分题量、训练步数和随机种子的影响 |
| [04 · 进位链泛化矩阵](transfer/README.md) | 固定训练预算，测试 12 种训练上限，再只改一个输入位观察错误 | 能用成对样本检验自己对模型的猜测 |

**第一次做，先打开 [一道 5 + 3 如何走进模型](basics/START.md)。** 接着从仓库根目录执行下面两条命令。

```bash
cd basics
python lab_check.py
```

第一次会停在 `bits`，提示下一步。打开 [student.py](basics/student.py)，把对应的 `raise NotImplementedError(...)` 换成你的实现，保存后重跑检查。它会告诉你何时切换到 [fit.py](basics/fit.py)。卡住时可以查 [分步提示](basics/TRAIN.md) 和 [接口速查](basics/API.md)。

## 怎样算学会了？

第一阶段把两个 8 位整数拼成 16 个输入，模型一次输出 9 个分数。多出来的一位用来表示最高进位，例如 `255 + 1 = 256`。每一位分数大于等于零就预测为 1。训练时把原始分数交给 `BCEWithLogitsLoss`。

假设 3 道题里有 2 道全对，剩下一道只错了 1 位。

| 指标 | 计算 | 结果 |
| --- | --- | ---: |
| `bit` 逐位正确率 | 27 位里有 26 位正确 | 96.30% |
| `exact` 整题正确率 | 3 道里有 2 道全对 | 66.67% |

第一阶段把交换加数的两道题分到同一组，避免模型训练时看过 `5 + 3`，测试时又遇到 `3 + 5`。第二阶段再把一整类进位更长的题留到测试时，看看这两个指标会发生什么变化。

## 想先看完整实验？

以下命令都从仓库根目录运行。参考实现会在临时目录中和练习文件组合，保留你写过的代码。训练结果写入当前目录下的 `runs/`。

```bash
python reference.py basics --epochs 20 --device cpu
python reference.py carry --quick --device cpu
python reference.py carry --cutoff 5 --epochs 50 --device cpu
```

最后一条会分别训练两个 12 位加法器。先猜一猜，训练只见过最长链不超过 5 的题，遇到链长 6 时整题正确率会是多少？跑完后打开输出目录里的 `observations.md`，找标为 `6` 的链长行，再看 `short_errors.csv` 里究竟错了哪几位。

[参考实现和自测](solutions/README.md) · [已有实验结果与复现方法](scale/README.md)
