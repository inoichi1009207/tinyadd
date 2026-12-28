# TinyAdd ｜ 自己写一个 PyTorch 训练程序

先看 [README.md](README.md) 的顺序表。打开 student.py 与 fit.py，具体接口查 [API.md](API.md)。每写完一项，保存文件并在同一目录执行下面的命令。

```sh
python lab_check.py
```

它只跑小样例，遇到第一个没写完的地方会停下来。完成一节就重新执行。训练入口是 `fit.py`。

**你需要编写的部分**　用自己的 student.py 提供样本、网络、一轮训练和计数。fit.py 里由你把 Dataset、DataLoader、损失、优化器、验证、存取和整个多轮实验串起来。已有代码只负责命令行、划分、环境、结果写盘和检查。进位链分析留到以后。

## 两层循环分别归谁写

| 何时发生 | 做什么 | 在哪里写 |
|---|---|---|
| 一次实验开始时 | 准备训练、验证、测试三个加载器，初始化一套模型、损失和优化器 | fit.py 的 fit 与 setup |
| 每一轮 | 遍历训练集更新参数，再过一遍验证集 | fit.py 的 fit |
| 每个训练批次 | 预测、计算损失、反传、更新一次、记录损失 | student.py 的 train_epoch |
| 每个验证批次 | 只预测，累计正确位数和整题正确数 | fit.py 的 evaluate 和 student.py 的 counts |
| 一次实验结束时 | 保存参数，重建模型，最后只评一次测试集 | fit.py 的 roundtrip 与 fit |

先读最后的 G，想清楚主程序会调用谁。再从 0 开始写。以下每节的样例仅需在相应函数写好后运行。小片段可以在项目目录的 Python 交互环境中试，统一先执行 `import torch, fit`。改过文件后重开解释器，或直接用自测命令。

## 0 ｜ student.py · bits 和 make_example

### 01　给一个整数换一种写法

从最小的问题起步。给你 5，希望函数返回一个列表。5 = 1 + 4，所以按位权 1、2、4、8 的顺序填入 1、0、1、0。若要求 8 位，再补四个 0。

先在函数里搭好这个循环，想办法把注释换成操作。

```python
out = []
for i in range(width):
    ...  # 取出 n 的第 i 位，追加到 out。可查 API.md 0a
return out
```

试着手算 `(5 >> 2) & 1`。如果明白为什么是 1，就能把任意一位取出来了。上面的 ... 在函数里可以运行，但不会往列表里放东西。

### 02　把一道题准备成训练样本

沿用 5，再加上 3。先起三个临时变量名，分别装下表的三行。每行都可以由刚写的 bits 产生。

| 临时变量 | 低位在前的列表 | 去向 |
|---|---|---|
| a_bits | [1,0,1,0,0,0,0,0] | x 的前半 |
| b_bits | [1,1,0,0,0,0,0,0] | x 的后半 |
| sum_bits | [0,0,0,1,0,0,0,0,0] | y |

想到返回值就停。这里不用读文件、遍历 65,536 道题，也不用创建 DataLoader。假设把 5+3 和 7+1 放在一起，X 为 [2,16]，Y 为 [2,9]。两题答案都为 8，但输入不同。

## A ｜ fit.py · AdditionDataset

先完成 student.py 里的 bits 和 make_example。bits(a, 8) 与 bits(b, 8) 各负责 8 位，标签固定 9 位。现在把数据来源简化成三道题。

```python
pairs = [(5, 3), (7, 1), (255, 1)]
ds = fit.AdditionDataset(pairs)
x, y = ds[0]
print(len(ds), x.shape, y.shape, x.dtype)
# 3 torch.Size([16]) torch.Size([9]) torch.float32
```

在 fit.py 里做三次小决定。

1. `__init__` 要让其他两个方法以后还能访问传入的列表。用实例属性保存，例如 `self.pairs = pairs`。这一步还没拿到索引。
2. `__len__` 返回实际题数。别写死 65,536，验证集和小样例有不同长度。
3. `__getitem__` 先通过下标得到两个整数，调用 `s.make_example(a, b)`，再分别把两个列表变成浮点张量。接口示例为 `torch.tensor([1, 0], dtype=torch.float32)`。返回两个张量构成的元组。

**为什么要转成张量？** 默认批处理遇到每个样本都是 Python 列表时，会按列表位置分别收集数据。让每条输入先成为一维 Tensor，后面才会自然得到一个 [B,16] 的 Tensor。到这一步，x 只有 [16]，还没有 batch 维。

## B ｜ fit.py · make_loader

写 make_loader。先用整数对列表构造上面的 Dataset，再把它交给 DataLoader。接口有 `DataLoader(ds, batch_size=大小, shuffle=布尔值, drop_last=False)`。训练才打乱，批大小使用传入参数。

```python
loader = fit.make_loader([(5, 3), (7, 1), (255, 1)], 2, False)
for X, Y in loader:
    print(X.shape, Y.shape)
# torch.Size([2, 16]) torch.Size([2, 9])
# torch.Size([1, 16]) torch.Size([1, 9])
```

现在自己验证之前问的 cat 和 stack。这里故意让验证加载器不打乱，保证能按下标对拍。

```python
u = loader.dataset[0][0]
v = loader.dataset[1][0]
X, Y = next(iter(loader))
print(torch.cat([u, v]).shape)  # [32]
print(torch.stack([u, v]).shape)  # [2,16]
print(torch.equal(X, torch.stack([u, v])))  # True
```

能说清楚为什么这一次的两道题要分两行，而单道题的两个加数却能拼成一行，就完成了这一关。

## C1 ｜ student.py · build_model

输入已经是 [B,16]，不用展平。在 nn.Sequential 里依次放入三个带偏置的线性层，前两层后各加一个 ReLU。返回整个模型。最后一层保留原始分数。

```python
import torch, student

m = student.build_model()
print(m(torch.zeros(2, 16)).shape)  # torch.Size([2, 9])
print(sum(p.numel() for p in m.parameters()))  # 19849
```

## C2 ｜ fit.py · setup

先按 student.py 的 build_model 给出 16 → 128 → 128 → 9 的网络。再在 fit.py 里写 setup(device, lr)。先按顺序在纸上列出要返回的三个对象。

| 对象 | 接口提示 | 检查点 |
|---|---|---|
| model | `s.build_model()`、`.to(device)` | 将模型放到目标设备，再创建优化器 |
| loss_fn | `nn.BCEWithLogitsLoss()` | 多个位可以同时为 1，模型末端保留原始分数 |
| optimizer | `torch.optim.Adam(参数迭代器, lr=学习率)` | 传入刚创建的那个模型的 parameters()，使用传入的 lr |

**动手看一下刚创建的对象。** 这段在 CPU 上就能做。

```python
import torch, fit

loader = fit.make_loader([(5, 3), (7, 1), (255, 1)], 2, False)
m, criterion, opt = fit.setup(torch.device("cpu"), 0.001)
X, Y = next(iter(loader))
Z = m(X)
L = criterion(Z, Y)
print(Z.shape, L.shape, L.requires_grad)
# torch.Size([2, 9]) torch.Size([]) True
print(next(m.parameters()).grad)  # 尚未反传，预期 None
```

想一想，若每轮都重建优化器，Adam 之前累计的一阶、二阶矩还能保留吗？若每轮都重建模型，哪些学习成果还在？

## D ｜ student.py · train_epoch

回到 student.py 的 train_epoch。这个函数只领到一轮数据。准备两个计数器，一个存全轮损失总和，一个存已经处理的题数。切换到训练模式，因为上一轮的 evaluate 会把模型留在 eval 状态。

每批依次解决下面的问题。把右侧接口填进你自己的循环里。

| 目标 | 接口 |
|---|---|
| 将一批题与标签送到同一设备 | `x.to(device)`，接住返回值，y 同理 |
| 清掉旧梯度 | `optimizer.zero_grad()` |
| 让网络读题 | `model(x)` |
| 让损失函数比较分数和标签 | `loss_fn(z, y)` |
| 沿计算图反向求导 | `loss.backward()` |
| 用梯度修改权重 | `optimizer.step()` |
| 记账 | `loss.item()` 与 `x.size(0)` |

每批损失是均值，先乘实际题数再累加。所有批次结束后只除一次，返回 Python float。别把阈值判断放在反传前，也别把整个循环包进 no_grad。

```sh
python examples.py 4
python examples.py 4 --mine
```

小样例给你三道题、两批数据和一个方便手算的 SGD 优化器。应看到权重从 0 变成 0.05，再到约 0.09875。正式训练由 setup 传入 Adam，所以 train_epoch 不能把优化器写死。原始未引导版若缺少 examples.py，运行 lab_check.py 也能检查这一步。

## E1 ｜ student.py · counts

### 手工制造一次错误，检查判分

真实和为 8。假设第一行分数是 [-2,-2,-2,2,-2,-2,-2,-2,-2]。按非负判 1 后，只有第 3 位为 1，刚好是 8。如果第二行第 2 位也给了正分，模型就会把 8 错答为 12。

| 行 | 对错表，低位在前 | 正确位数 | 整题得分 |
|---|---|---:|---:|
| 第一题 | ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓ | 9 | 1 |
| 第二题 | ✓ ✓ ✗ ✓ ✓ ✓ ✓ ✓ ✓ | 8 | 0 |

这里应返回 (17,1)。先生成一张布尔表，再对整张表数 True，最后逐行检查是否全为 True。student.py 里还有一个错两位的独立样例，期望 (16,1)。

## E2 ｜ fit.py · evaluate

先补 student.py 的 counts，复用它返回的两个整数。然后写 fit.py 的 evaluate。这个函数在验证集和测试集上都能用。

- 进入函数先用 `model.eval()` 改变模块模式。用 `with torch.no_grad():` 包住预测循环，或用 `@torch.no_grad()` 装饰整个函数。一个控制模块行为，一个控制梯度记录。
- 每批在同一设备上算分数和 `s.counts(z, y)`。不要更新参数。用 `y.numel()` 取该批总位数，`len(y)` 取该批题数。
- 全部加完再除。返回两个 Python float，先逐位、后整题，取值在 0 到 1 之间。

**用反例查错。** 三道题分成两批。第一批两题全对，第二批唯一的一题错了一位。整题准确率是 2/3，逐位准确率是 26/27。直接平均两批的整题准确率会得到 1/2。自测会构造这个反例。

## F ｜ fit.py · roundtrip

写 roundtrip。输入是已有模型、保存路径和设备。输出是加载成功的新模型。

1. `model.state_dict()` 获取模型状态，`torch.save(对象, path)` 写到传入的位置。
2. 用相同的 build_model 创建另一个网络并放到目标设备。
3. `torch.load(path, map_location=device, weights_only=True)` 读取刚刚写下的状态。用新模型的 `load_state_dict(状态)` 装入参数。
4. 切到评估模式，返回新模型对象。注意 load_state_dict 的返回值是加载情况，不是模型。

自测会在临时目录存一次，比较同一输入重载前后的原始分数。这里只练习保存供推理使用的模型。断点续训还需记录优化器状态、轮次等信息。

## G ｜ fit.py · fit

最后在 fit.py 的 fit 里填写训练主流程。以下缩进是伪代码。传给 fit 的参数都是可变配置，不能把轮数、学习率和批大小写死。函数里调用本文件的 setup、evaluate、roundtrip，以及 s.train_epoch。

```text
拿到三份整数对列表
分别创建三个加载器，只有训练打乱
创建一套模型、损失函数和优化器
重复 epochs 次
    用训练加载器更新整个模型一轮，拿到 loss
    用验证加载器得到 val_bit 和 val_exact
    把 (loss, val_bit, val_exact) 作为一个元组追加到 history
保存末轮，读取到另一个模型
只用这个新模型跑一次测试集
返回 history 和测试集结果二元组
```

用 `history.append((a, b, c))` 保存一条记录。最终返回值形如 `([(0.61, 0.69, 0.03), (0.50, 0.75, 0.06)], (0.74, 0.05))`。这些值只示意结构。小检查会验证调用顺序、模型与优化器是否跨轮复用，以及最终是否使用重载模型。

## 第一次跑通

```sh
python lab_check.py
python fit.py --quick
python fit.py
```

- 第一条从已经实现的函数开始验证。未完成时退出是预期行为。它会在极小数据上调用你的代码。
- 第二条取 257 道训练题，batch 大小 64，跑两轮。应有 5 批 × 2 轮 = 10 次更新。它只查流程，整题正确率可能为 0。
- 第三条用完整划分训练 20 轮。默认优先使用可用的 CUDA，启动时会显示实际设备。若想强制使用显卡，运行 `python fit.py --device cuda`。CPU 用 `--device cpu`。默认在训练结束后汇总打印，想看实时进度可在 fit 的轮次循环中加 print。

运行结束后，打开终端打印的目录。`model.pt` 存权重，`history.csv` 存每一轮的训练损失和验证准确率，`test.csv` 存最后重载模型的两项测试准确率。每次运行都创建新目录。
