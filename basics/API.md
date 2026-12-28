# TinyAdd ｜ 接口速查

按 [README.md](README.md) 与 `lab_check.py` 的顺序排列。B 在形状里表示当前批的题数。两个文件的 import 已经准备好。在 fit.py 调用 student.py 的函数时加 `s.`。在 student.py 内部可直接调用同文件函数。

## 0a · student.py · bits

| 写法 | 返回值或作用 |
|---|---|
| `range(4)` | 依次给出 0、1、2、3 |
| `n >> i` | 对这里的非负整数右移 i 位 |
| `n & 1` | 最低位的整数值 0 或 1 |
| `(13 >> 2) & 1` | 13 写成 1101，从右数编号 2 的位是 1 |
| `v = []`，然后 `v.append(t)` | 把 t 放到末尾。append 自身返回 None |
| `[i*i for i in range(3)]` | 列表推导式，结果为 [0, 1, 4] |
| `f"{6:04b}"` | 字符串 0110，高位在左。只用来对拍 |

**约定**　下标 0 存个位。解码时列表第 i 项的权重是 2 的 i 次方。在 Python 中，幂运算写 `**`，`^` 表示按位异或。

## 0b · student.py · make_example

| 写法 | 作用 |
|---|---|
| `[1, 2] + [3, 4]` | 得到 [1, 2, 3, 4]。两个张量用 + 则执行逐元素加法或广播 |
| `return u, v` | 返回二元组，调用方可用 `x, y = f(...)` 解包 |
| `len(x)` | 列表长度。对形状 [B,16] 的张量返回 B |
| `torch.tensor(rows, dtype=torch.float32)` | 将一条列表变成一维浮点张量，放在 A 步做 |
| `X.shape`，`X.size(0)` | 完整形状、第一维长度 |
| `X.dtype`，`X.device` | 数据类型、所在设备 |
| `torch.cat([u,v], dim=0)` | 两个长度为 8 的一维张量拼成长度 16，作为扩展了解 |
| `torch.stack([u,v])` | 上面两条一维张量叠成 [2,8]，新增一维 |

make_example 返回两个列表就停。下一步由你写的 __getitem__ 把它们分别转成张量。


## A · fit.py · AdditionDataset

| 写法 | 含义 |
|---|---|
| `self.pairs = pairs` | 构造函数里保存传入的对象。左边的属性名可以自定，右边是参数名 |
| `len(self.pairs)` | 题目数量，供 __len__ 返回 |
| `a, b = self.pairs[index]` | 按下标取出整数对并解包 |
| `s.make_example(a, b)` | 调用 student.py 中已有的样本构造函数 |
| `torch.tensor(v, dtype=torch.float32)` | 整数列表变成浮点张量。x 和 y 各做一次 |
| `ds[i]` | 触发 __getitem__，得到 (x, y) |

## B · fit.py · make_loader

| 写法 | 含义 |
|---|---|
| `AdditionDataset(pairs)` | 用传进来的列表建立数据集 |
| `DataLoader(ds, batch_size=2, shuffle=False, drop_last=False)` | 每批最多 2 题，保持顺序、保留末批。正式代码使用传入的 batch_size 和 training |
| `next(iter(loader))` | 临时取第一批。训练时用 for 遍历 |
| `len(loader.dataset)`、`len(loader)` | 当前数据集题数、批次数 |
| `torch.equal(X, Z)` | 检验两张量的形状与元素值是否一致 |

## C1 · student.py · build_model

| 接口 | 输入与输出 |
|---|---|
| `nn.Linear(d_in, d_out)` | 构造带偏置的全连接层。输入 [B,d_in]，输出 [B,d_out]。权重形状 [d_out,d_in] |
| `nn.ReLU()` | 对每个元素取 max(0,x)，形状不变 |
| `nn.Sequential(layer1, layer2, ...)` | 按顺序调用各个层，整个对象也是 nn.Module |
| `model(x)` | 执行前向传播，得到新张量。这里传整个 batch |
| `model.parameters()` | 遍历注册参数，供优化器使用 |
| `sum(p.numel() for p in model.parameters())` | 总参数量。默认带偏置的线性层有 (d_in + 1) × d_out 个参数 |

小例子只用来辨认 Python 语法。三个输入特征变成四个隐藏特征。

```python
block = nn.Sequential(nn.Linear(3, 4), nn.ReLU())
u = torch.zeros(2, 3)
v = block(u)  # [2,4]
```

你要返回模型对象。这里每条输入已经是一维向量，不用 Flatten。模型最后给出 9 个可正可负的实数分数，即 logits。输出端不接 ReLU、Softmax 或 Sigmoid。


## C2 · fit.py · setup

| 写法 | 含义 |
|---|---|
| `s.build_model()` | 新建网络，交给当前实验 |
| `model.to(device)` | 移动模型，再构造优化器 |
| `nn.BCEWithLogitsLoss()` | 原始分数和目标都是 [B,9]，返回默认平均损失 |
| `torch.optim.Adam(model.parameters(), lr=lr)` | 绑定刚建好的网络，使用传进来的学习率 |
| `next(model.parameters()).device` | 看第一个参数的实际设备 |
| `optimizer.param_groups[0]["lr"]` | 查看优化器第一组参数的学习率 |

返回顺序是 (model, loss_fn, optimizer)。不要把模型类或尚未实例化的损失函数类传下去。

## D · student.py · train_epoch

外层将五个对象传进来。不要在函数里重新初始化模型和优化器，否则上一轮的参数或 Adam 状态会丢失。

| 拿到的东西 | 常用写法 | 注意点 |
|---|---|---|
| 模型 | `model.train()` | 开启训练模式。上一轮 evaluate 会切换到 eval |
| 数据加载器 | `for x, y in loader:` | 每次给一个 batch，形状 [B,16] 与 [B,9]。最后一批可以更小 |
| 设备 | `x = x.to(device)` | 使用返回值，y 也要移动。模型已由 setup 移动 |
| 预测分数 | `z = model(x)` | [B,9] 浮点数，不能先四舍五入 |
| 损失函数 | `loss = loss_fn(z, y)` | 先预测后标签。得到一个标量张量 |
| 优化器 | `optimizer.zero_grad()` | 每批反传前清理上次的梯度，放在前向之前也可以 |
| 损失张量 | `loss.backward()` | 计算梯度并累积到各参数的 .grad |
| 优化器 | `optimizer.step()` | 使用梯度更新参数 |
| 标量 | `loss.item()` | 读出 Python 数值，供日志与统计使用。在原 loss 上做 backward |
| 样本数 | `x.size(0)` 或 `len(x)` | 当前批大小。`len(loader)` 返回批次数 |
| 返回值 | `return total / n` | total 为按批大小加权的总和，n 为样本数。放在循环外 |

**为什么要加权？** 假如两批分别有 4 题和 1 题，批损失为 0.3 和 0.8，则五题平均为 (4 × 0.3 + 1 × 0.8) / 5 = 0.4。直接平均批均值会得到 0.55。这里每题都是 9 位，所以按题加权等价于按位加权。这条曲线记录训练过程，每批计算时的权重可能不同。

**为什么用这个损失？** `nn.BCEWithLogitsLoss()` 把 Sigmoid 和二元交叉熵合在一起。它默认对全部 B × 9 个位置取平均，期望预测与目标同形，目标为浮点值。每题可以有多个位为 1，九位分别判定。此处无需将九个分数归一化成和为 1 的分布。

## E1 · student.py · counts

给定 B 行、每行 9 个分数。Sigmoid 在 0 处取 0.5 且单调递增。因此把概率 ≥ 0.5 判作 1，等价于把 logit ≥ 0 判作 1。

| 写法 | 形状与结果 |
|---|---|
| `z >= 0` | [B,9] 布尔张量 |
| `pred == target` | 逐元素相等，得到 [B,9] 布尔张量。True 和 1.0 比较相等 |
| `ok.sum()` | 标量张量，统计 True 的总数 |
| `ok.all(dim=1)` | 每行的所有位是否都正确，得到 [B] |
| `ok.all(dim=0)` | 每列是否全对，得到 [9]。这里不能当作整题结果 |
| `ok.sum().item()` | 从标量计数张量取出 Python int |
| `ok.float().mean().item()` | 求比例。题目要求返回计数，外层会计算比例 |
| `torch.sigmoid(z)` | 逐位转成概率，了解即可 |
| `z.argmax(dim=1)` | 每行只选一个最大分数的位置。它无法表示这道题的九个二元决定 |

例子取两道三位小题，正确情况分别为 [真, 真, 真] 和 [真, 假, 真]。逐位对 5 个，整题对 1 道，计数返回 (5, 1)。把不同批次的计数相加，再分别除以总位数和总题数。


## E2 · fit.py · evaluate

| 写法 | 含义 |
|---|---|
| `model.eval()` | 让模块进入评估模式 |
| `with torch.no_grad():` | 缩进范围内不为反向传播记录运算 |
| `@torch.no_grad()` | 另一种写法，放在 def evaluate 上一行，作用于整个函数 |
| `s.counts(z, y)` | 本批的正确位数与整题正确数 |
| `y.numel()`、`len(y)` | 总位数和总题数，作为两个比率各自的分母 |
| `torch.is_grad_enabled()` | 在验证循环里面应为 False |

## F · fit.py · roundtrip

| 写法 | 含义 |
|---|---|
| `torch.save(model.state_dict(), path)` | 保存参数和注册缓冲区。优化器状态另计 |
| `s.build_model().to(device)` | 创建一个同结构的新网络 |
| `torch.load(path, map_location=device, weights_only=True)` | 读取你自己保存的模型状态 |
| `other.load_state_dict(state)` | 把状态装入新网络。返回加载信息，别把返回值赋给 other |
| `other.eval()` | 切到评估模式，最后返回 other |
| `torch.testing.assert_close(u, v)` | 检查重载前后相同输入的分数是否足够接近 |

## G · fit.py · fit

| 调用 | 接收的返回值 |
|---|---|
| `make_loader(pairs, batch_size, training)` | 一个加载器，三份数据分别调用。training 依次为 True、False、False |
| `setup(device, lr)` | (model, loss_fn, optimizer)，在轮次循环外创建一次 |
| `range(epochs)` | 按传入的轮数循环，别写死 20 |
| `s.train_epoch(model, loader, loss_fn, optimizer, device)` | 一个 Python float |
| `evaluate(model, loader, device)` | (bit, exact)，两个比例 |
| `history.append((loss, val_bit, val_exact))` | 把一条记录作为一个元组加入列表，append 返回 None |
| `roundtrip(model, path, device)` | 新模型，交给最后一次 evaluate |

## 选做 · student.py · longest_carry

只用 Python。可复用第 01 题的 `bits`，配合 `zip(u,v)` 同时取两列。用 `max(best, current)` 更新历史最大值。这里累加的是链长，与答案里有多少个 1 没有直接关系。

| 本位两个原始输入 | 对当前链的处理 |
|---|---|
| 00 | 接下来没有进位，当前长度清零 |
| 01 或 10 | 已有进位就延长一位，否则仍为零 |
| 11 | 无论上一位如何，本位都产生进位。按本实验定义，新链从 1 开始 |

## 快速排错

- **mat1 and mat2 shapes cannot be multiplied**　先打印 x.shape，检查两串 8 位是否拼成 16 位。
- **Target size … must be the same as input size**　输出层给出 9 位，标签也要留最高进位。不要对输出做 squeeze。
- **does not require grad**　检查训练段是否套了 no_grad、使用了 detach、提前做阈值比较或把 loss 换成了 .item()。
- **Expected all tensors to be on the same device**　检查 x、y 是否都接收了 .to(device) 的返回值。
- **D 阶段权重或均值不对**　先看 return 缩进，再数每批的清梯度、反传、更新次数。单测故意使用 2、2、1 三批。
- **E1 阶段偶尔差 1**　零分按 1 计。用 >=，别对 0.5 调 round。
- **训练能跑但整题准确率低**　先用一批数据核对位序、损失和阈值。全对比逐位对严格得多。

## 可选原文

[PyTorch 训练循环](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) · [二元交叉熵](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html) · [按维度求 all](https://docs.pytorch.org/docs/stable/generated/torch.all.html) · [模型保存与读取](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)
