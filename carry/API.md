# TinyAdd 02 · Python 与项目接口速查

在 VS Code 里用 `Ctrl+Shift+V` 预览，用 `Ctrl+F` 直接搜函数名。写第一题先看第 1～3 节。四个练习都只处理 Python 对象，张量从第 7 节才开始出现。

[1 类型与名字](#1-类型与名字) · [2 随机数](#2-随机数) · [3 位运算与候选题](#3-位运算与候选题) · [4 精确链长](#4-精确链长) · [5 配额与去重](#5-配额与去重) · [6 实验划分](#6-实验划分) · [7 训练接口](#7-训练接口) · [8 自查与命令](#8-自查与命令)

## 1 类型与名字

### Pair 到底是什么

`carry.py` 开头定义了两个**类型别名**。右侧是 Python 的类型写法，左侧是这个项目起的短名字。

```python
Pair = tuple[int, int]
Quotas = dict[int, int]
```

类比 C++ 的 `using Pair = std::pair<int, int>`。Python 里直接写 `(a, b)` 就能构造一个二元组。用 `p[0]`、`p[1]` 取值，也可以直接解包。下面的代码在项目目录里就能运行。

```python
from carry import Pair, Quotas

p: Pair = (14, 2)
a, b = p
print(type(p))  # <class 'tuple'>
print(p[0], p[1])  # 14 2
print(a + b)  # 16
assert isinstance(p, tuple)
```

返回一道题时，写 `return a, b` 或 `return (a, b)` 都行。`return Pair(a, b)` 会报错。`Pair` 展开后是带类型参数的元组标注，在 `isinstance` 里应检查 `tuple`。需要确认元素时，另查长度和每个元素的类型。

### 读懂一行函数声明

```python
from random import Random
from carry import Pair


def propose(width: int, carry: int, rng: Random) -> Pair: ...
```

把它读成「给我两个整数和一个随机数生成器，我返回一对整数」。

|片段|名字的来源|运行时的例子|
|---|---|---|
|`propose`|`data_lab.py` 里要由你实现的函数|`propose(5, 3, rng)`|
|`width: int`|参数名和 Python 内置类型|位宽 `5`，每个数允许 0～31|
|`carry: int`|这里的局部参数名|目标链长 `3`，和文件名 `carry.py` 同名不冲突|
|`rng: Random`|变量名由作者取，类从 `random` 导入|`rng = Random(42)`|
|`-> Pair`|`from carry import Pair`|某次可返回 `(14, 2)`|

标注供读者、VS Code 和静态检查器使用。它不会自动创建对象、把列表变成元组或替函数写好 return。`...` 在此仅省略函数体。

### 对照表

|Python 标注|变量里实际装的东西|近似 C++ 写法|
|---|---|---|
|`int`、`bool`、`str`|`12`、`True`、`"test"`|`int`、`bool`、`string`。Python 整数支持任意精度|
|`Pair`|`(14, 2)`，两个整数|`pair<int,int>`|
|`list[Pair]`|`[(14, 2), (7, 1)]`，有顺序，可重复|`vector<Pair>`|
|`set[Pair]`|`{(2, 14), (1, 7)}`，按值去重|`set<Pair>` 的查重用途，Python 集合不保证有序|
|`Quotas`|`{0: 3, 5: 2}`，链长 → 需要的题数|`map<int,int>` 的映射用途，Python 字典按插入顺序遍历|
|`dict[str, Quotas]`|`{"valid": {0: 8, 1: 8}}`，计划的一部分|`map<string, map<int,int>>`|
|`dict[str, list[Pair]]`|`{"valid": [(14, 2)]}`，实际数据的一部分|`map<string, vector<Pair>>`|
|`tuple[int, ...]`|`(27, 21, 12, 4)`，整数个数可变长，元组本身不可修改|只读整数序列|
|`Random`|一个会记住当前随机状态的对象|用途类似 `mt19937`|
|`-> None`|成功时不返回有用值，可能原地修改对象或抛异常|用途类似 `void`|

**三个容易撞名的地方**　`Pair` 表示一个类型，`pair` 常用作某道题的变量名，`pairs` 通常是很多道题的列表。`Quotas` 表示类型，`quotas` 是实参。`Random` 是类，`rng` 是实例，`seed` 是创建实例时传入的整数。

## 2 随机数

```python
from random import Random

rng = Random(42)
print([rng.randint(1, 100) for _ in range(3)])  # [82, 15, 4]
u, v = rng.choice([(0, 1), (1, 0)])
assert u + v == 1
```

|接口|返回值或作用|使用场景|
|---|---|---|
|`Random(seed)`|新的随机数生成器|第 4 题已创建，前 3 题直接用传进来的 `rng`|
|`rng.randrange(n)`|整数，0 ≤ 结果 < n|`randrange(2)` 抽一个 bit|
|`rng.randrange(lo, hi)`|整数，左闭右开|`randrange(2, 5)` 抽 2、3、4|
|`rng.randint(lo, hi)`|整数，两端都能取到|`randint(0, 2)` 抽 0、1、2|
|`rng.choice(seq)`|从非空序列均匀选一个元素|元素本身可以是元组，直接用 `u, v` 接住|
|`rng.getrandbits(w)`|0 到 2 的 w 次方减一的整数|允许前导零，不能保证特定链长|
|`rng.random()`|范围 [0, 1) 的浮点数|自定义概率判断|
|`rng.shuffle(rows)`|就地打乱列表，返回 `None`|单独调用，下一行再 `return rows`|
|`rng.sample(rows, k)`|按位置无放回抽 k 个，返回新列表|原列表有重复值时，抽出的值仍可重复|

每次用同一个 `rng` 抽取都会推进它的状态。在循环里反复 `Random(42)` 会反复从同一起点开始，去重时尤其容易卡住。

## 3 位运算与候选题

### 第 1 题 · propose

`propose(width, carry, rng) -> Pair`。输入为两个整数和生成器。输出为候选加数 `(a, b)`。当 carry 为 0 时必须没有进位，否则允许最长链超过目标值。

|写法|含义|例子|
|---|---|---|
|`range(w)`|产生 0～w−1 的列编号|`list(range(3))` 得到 `[0, 1, 2]`|
|`range(i, i + c)`|连续 c 列，从 i 开始|`range(1, 4)` 覆盖 1、2、3|
|`i < j < i + c`|两个条件都成立|只覆盖起点之后的传播列|
|`1 << j`|只将第 j 位设为 1 的整数|`1 << 3` 得 8|
|`(a >> j) & 1`|读第 j 位|`(14 >> 2) & 1` 得 1|
|<code>a &#124;= u &lt;&lt; j</code>|按位或写入。写 0 无法清除已有的 1|从 0 开始，每列写一次|
|`a & b`|共同为 1 的位置|可产生新进位的列|
|`a ^ b`|两位不同的位置|可传播进位的列。乘方写 `**`|
|`n.bit_count()`|二进制中 1 的个数|`14` 是 1110，共 3 个 1|

设 `width=5`、`carry=3`。起点只能是 0、1、2，起点为 2 时刚好覆盖第 2、3、4 列。若 `carry=width`，起点只有 0。第 0 列永远指最低位。

```python
a = 0
u, j = 1, 3
a |= u << j
print(a, format(a, "05b"))  # 8 01000
print((a >> j) & 1)  # 1
```

|位置|允许的 (u,v)|抽样要求|
|---|---|---|
|carry 为 0 的所有列|00、01、10|每列三选一|
|指定链的起点|11|固定|
|后续传播列|01、10|每列独立二选一|
|其余自由列|00、01、10、11|每列独立四选一|

这里的 01 表示元组 `(0, 1)`。Python 代码中不能直接写十进制整数 `01`。输出时要返回两个完整加数，不能只返回最后一列的 `u, v`。

## 4 精确链长

### 第 2 题 · generate_pair

`generate_pair(width, carry, rng) -> Pair`。参数同第 1 题，返回值要求最长链**恰好**等于 carry。下面四个函数都已经在 `carry.py` 里实现。

|调用|返回值|作用|
|---|---|---|
|`validate(width, c)`|成功时 `None`|检查 1 ≤ width ≤ 32 且 0 ≤ c ≤ width，失败抛 `ValueError`|
|`longest_carry(a, b)`|`int`|实际最长链长，包含起始列|
|`chain_stats(a, b)`|`tuple[int, int]`|最长链长、并列最长链的数量。单独使用时需导入|
|`accept(a, b, carry, rng)`|`bool`|检查实际长度，并对存在多个合法起点的候选做抽样校正|

```python
from random import Random
from carry import longest_carry, chain_stats, accept

rng = Random(42)
p = (14, 2)
assert longest_carry(*p) == longest_carry(14, 2) == 3
assert accept(14, 2, 3, rng)
assert longest_carry(30, 2) == 4
assert not accept(30, 2, 3, rng)
assert chain_stats(5, 5) == (1, 2)
```

`*p` 在调用处把元组拆成两个位置参数。`longest_carry(p)` 只传了一个对象，会缺少第二个参数。`chain_stats(5, 5)` 的结果碰巧也是两个整数，但语义是长度和条数，不能当加法题使用。

**为什么有时长度相等还会拒绝？** (5, 5) 有两列独立的 11，从两个起点都可以造出同一道题。按第 1 题规定的抽法，`accept` 以 1/2 的概率保留这道候选题，抵消重复命中的影响。每道候选只调用一次 `accept`，失败后要重新出题。

|控制流|作用|
|---|---|
|`for _ in range(10_000):`|最多尝试一万次，`_` 只是这里不用的循环变量|
|`continue`|结束这一次循环，进入下一次尝试|
|`break`|退出最近一层循环，接着执行循环后的代码|
|`return a, b`|立即结束整个函数，交回一个元组|
|`raise RuntimeError("抽样次数超限")`|尝试耗尽时给出明确错误，避免返回 `None`|

## 5 配额与去重

### 第 3 题 · generate_dataset

`generate_dataset(width, quotas, rng, used) -> list[Pair]`。函数有两个可观察的结果。调用方拿到新的题目列表，同时传进去的 `used` 集合多出一批键。

```python
from carry import Pair, Quotas, key, check_quota

quotas: Quotas = {0: 3, 5: 2}
used: set[Pair] = {(1, 7)}
assert check_quota(12, quotas, used) is None
print(len(quotas), sum(quotas.values()))  # 2 种链长，共 5 道题
print(list(quotas.items()))  # [(0, 3), (5, 2)]
assert key(7, 1) in used
```

|接口|返回或副作用|容易误读的地方|
|---|---|---|
|`quotas.items()`|可以逐项遍历的键值对视图|`for c, n in quotas.items():` 中 c 是链长，n 是题数|
|`quotas[c]`|取链长 c 的配额|缺少该键会抛 `KeyError`|
|`quotas.get(c, 0)`|没有该键就返回 0|不会自动插入这个键|
|`quotas.keys()`、`quotas.values()`|全部键或全部值的视图|`for c in quotas` 默认遍历键|
|`[]`、`set()`、`{}`|空列表、空集合、空字典|特别注意空集合写 `set()`|
|`key(a, b)`|返回 `(min(a,b), max(a,b))`|项目函数，用于识别交换加数后的同一道题|
|`k in used`、`k not in used`|`bool`|集合只比较实际元素，需先统一方向|
|`used.add(k)`|原地加入一个键，返回 `None`|反复加入同一键不增加集合长度|
|`rows.append(p)`|在原列表末尾添加一道题，返回 `None`|`append((a,b))` 是一个参数，`append(a,b)` 会报错|
|`rows.extend(more)`|把另一批题逐个加到原列表|`rows.extend((a,b))` 会拆成两个整数|
|`left + right`|返回新的拼接列表|不会修改原列表|
|`len(rows)`、`len(used)`|当前列表长度、已占用键数|后者还包括之前批次的题|
|`check_quota(width, quotas, used)`|成功返回 `None`，容量不够抛 `ValueError`|只检查可用数量，不出题，也不更新 used|
|`capacity(width, c)`|该层最多有多少道无序题|`capacity(12, 12) == 1024`，需从 carry 单独导入|
|`counts_by_chain(width)`|每个链长的有序题数，元组下标就是链长|`counts_by_chain(3) == (27, 21, 12, 4)`，共 64 道|

### 同一题在两个容器里的样子

```python
from carry import key

p = (14, 2)
rows = [p]
used = {key(*p)}
print(rows)  # [(14, 2)]
print(used)  # {(2, 14)}
print(key(2, 14) in used)  # True
print(p in used)  # False
```

`rows` 记录模型看到的顺序。`used` 只回答“这对加数出现过没有”。两个加数换位后仍算同一道题。抽到重复题要重试，不能让剩余配额减少。`used = set()` 只会让局部变量指向另一个集合，调用方看不到后续新增的键。

## 6 实验划分

### 第 4 题 · make_splits

`make_splits(width, cutoff, seed, quick=False) -> dict[str, list[Pair]]`。`cutoff` 是短链的最大允许长度，`seed` 是整数种子。`quick=True` 使用小配额。这个函数内部已经有三行准备代码。

```python
from random import Random
from carry import Pair, plan

q = plan(12, 3, quick=True)
rng = Random(42)
used: set[Pair] = set()
print(q["common"])  # {0: 48, 1: 48, 2: 48, 3: 48}
print(q["common"][2])  # 48
```

`plan(width, cutoff, quick=False) -> dict[str, Quotas]` 只计算计划。`q["common"][2]` 是链长 2 的**配额**，而 `parts["short"][2]` 是短链训练集里的**第 3 道题**。同一个方括号，前者查字典键，后者按列表下标取值。

|按此顺序取配额|quick 题数|默认正式题数|该批题放到哪里|
|---|---:|---:|---|
|`q["valid"]`|32|2048|共用验证集|
|`q["test"]`|52|1664|共用测试集，含边界题|
|`q["common"]`|192|24576|两组训练集各引用一份，只抽一次|
|`q["short_extra"]`|64|8192|短链训练组额外题|
|`q["long_extra"]`|64|8192|混合训练组额外题|

五次出题共用同一个 `rng` 和同一个 `used`。最终只返回四个键。两组训练都使用同一批 common，再各自拼上额外题。用 `+` 新建列表，以免两组在同一个列表上连续追加。

|最终字典中的表达式|类型|12 位、cutoff=3、quick=True|
|---|---|---|
|`parts["short"]`|`list[Pair]`|256 题，C=0～3|
|`parts["mixed"]`|`list[Pair]`|256 题，C=0～11|
|`parts["valid"]`|`list[Pair]`|32 题，C=0～3|
|`parts["test"]`|`list[Pair]`|52 题，C=0～12 各 4 题|

实验配置允许 8 ≤ width ≤ 16，0 ≤ cutoff ≤ width−2。单题的 `validate` 允许更宽的范围。C 把起始位也算进去，故 12 位时 C 可以等于 12。此时答案总是 4096，在报告中单列为 `edge=12`。

### 命令行打印的统计从哪来

```python
from collections import Counter
from carry import longest_carry

rows = [(7, 1), (14, 2), (0, 1)]
hist = Counter(longest_carry(*p) for p in rows)
print(dict(sorted(hist.items())))  # {0: 1, 3: 2}
```

`Counter` 是标准库的计数器。括号内的生成器表达式依次产生 3、3、0。`sorted(hist.items())` 按链长排序，最后用 `dict(...)` 便于阅读。`hist[8]` 在没有此类样本时返回 0。

## 7 训练接口

**完成四题不需要写这一节的代码。** 下面用 `w` 表示位宽，`B` 表示实际批大小，`N` 表示样本数。一道题离开出题函数时仍然只是 `(a, b)`。

```python
from fit import AdditionDataset, make_loader
from student import build_model

rows = [(14, 2), (7, 1), (31, 1)]
ds = AdditionDataset(rows, width=12)
x, y = ds[0]
loader = make_loader(rows, batch_size=2, training=False, width=12)
X, Y = next(iter(loader))
z = build_model(12)(X)
assert x.shape == (24,) and y.shape == (13,)
assert X.shape == (2, 24) and Y.shape == z.shape == (2, 13)
```

### 项目里的函数

|名称与来源|输入、返回值和作用|
|---|---|
|`student.bits(n, width)`|整数 → 长度 w 的整数列表，最低位在前|
|`student.make_example(a, b, width=12)`|原题 → 两个列表，输入长 2w，标签长 w+1。答案由 a+b 生成|
|`fit.AdditionDataset(pairs, width)`|保存原题列表。`len(ds)` 给题数，`ds[i]` 给两个 CPU float32 张量|
|`fit.make_loader(pairs, batch_size, training, width)`|题目列表 → DataLoader。训练时打乱，末批保留|
|`student.build_model(width=12)`|返回网络。输入 [B, 2w]，输出 [B, w+1] 的原始分数|
|`fit.setup(device, lr, width)`|返回 `(model, loss_fn, optimizer)`，每个实验组独立创建一次|
|`student.train_epoch(model, loader, loss_fn, optimizer, device)`|修改模型权重，返回按样本数加权的一轮平均损失|
|`student.counts(logits, target)`|返回两个整数，分别是正确位数和整题全对数|
|`fit.evaluate(model, loader, device)`|返回两个比例，依次为逐位和整题正确率|
|`fit.roundtrip(model, path, device, width)`|保存本轮模型并重载，返回处于评估模式的新对象|
|`fit.test_by_chain(model, loader, pairs, width, device, path)`|保留测试顺序。返回字典，链长 → (题数, 正确位数, 整题正确数)，并写错题|
|`fit.fit(name, parts, device, epochs, batch_size, lr, width, seed, root)`|只训练一个组。这里的 parts 是三元组 (本组训练题, 验证题, 测试题)，外层从第 4 题返回的四键字典中取出|
|`fit.write_csv(path, header, rows)`、`fit.report(root, scores, width, cutoff, mode, config, test)`|前者写表，后者合并两组结果，生成 summary.csv 与 observations.md|
|`audit.verify(parts, width, cutoff, quick)`|核对四个集合的类型、范围、配额、重复、重叠和公共题方向，返回各组预期直方图|
|`audit.reference(a, b)`、`valid_pair(p, width)`、`require(condition, msg)`|独立逐列验算链长、检查整数对、条件不成立时抛出断言错误|

### PyTorch 快查

|调用|这次项目里的含义|
|---|---|
|`torch.tensor(values, dtype=torch.float32)`|把 0/1 列表变成浮点张量|
|`DataLoader(ds, batch_size=B, shuffle=training)`|每次取最多 B 道题，分别把输入和标签沿新的批次维堆叠|
|`next(iter(loader))`|创建一个迭代器并取第一批。遍历整轮时使用 `for x, y in loader`|
|`torch.manual_seed(seed)`|设置 PyTorch 随机种子。与 Python 的 `Random(seed)` 各自管理状态|
|`nn.Sequential(...)`、`nn.Linear(i, o)`、`nn.ReLU()`|顺序执行、把最后一维从 i 映射到 o、逐元素取 max(0,x)|
|`model.parameters()`、`torch.optim.Adam(..., lr=lr)`|把可迭代的模型参数交给优化器，lr 为学习率|
|`model.train()`、`model.eval()`|切换训练或评估模式。关闭梯度记录另用 `with torch.no_grad():`|
|`x = x.to(device)`、`model.to(device)`|输入张量接住返回值。模块的参数与缓冲区会原地迁移|
|`z = model(x)`、`loss_fn(z, y)`|计算预测分数，再用 `nn.BCEWithLogitsLoss()` 比较标签。默认返回标量损失|
|`optimizer.zero_grad()`、`loss.backward()`、`optimizer.step()`|清旧梯度、求本批梯度、更新权重|
|`loss.item()`、`x.size(0)`、`y.numel()`|取单元素数值、实际批大小、标签总位数|
|`(z >= 0) == y`、`correct.all(dim=1)`、`.sum().item()`|逐位判断、沿每行判断是否全对、统计 True 数量|
|`torch.cat(batches)`、`z[mask]`|沿已有的第 0 维拼批次，或按布尔掩码筛选题目|
|`(z >= 0).long() @ (2 ** torch.arange(w + 1))`|将预测位变为整数，与 [1,2,4,…] 做点积，每题还原一个和|
|`torch.save`、`torch.load`、`torch.testing.assert_close`|保存、加载、比较重载前后的输出。这里用 weights_only=True 加载权重|

## 8 自查与命令

### 名字不认识时，先定位定义

1. 在 VS Code 把光标放到 `Pair` 上按 F12，或按住 Ctrl 单击，项目中应跳到 `carry.py`。如果没有跳转，就搜 `Pair =` 和 `from carry import`。
2. 用 `type(p)` 看实际对象类型，用 `print(repr(p))` 看值。`type(Pair)` 查的是类型标注对象自身，和 `type(p)` 是两个问题。
3. 对本地函数可以用 `help(plan)` 看文档，或用下面的方式打印签名，不会运行函数体。

```python
from inspect import signature
from data_lab import propose
from carry import Pair, Quotas

print(Pair)  # tuple[int, int]
print(Quotas)  # dict[int, int]
print(signature(propose))  # 参数、注解和返回类型
```

### 看到报错时

|现象|先查哪里|
|---|---|
|`NameError: name 'Pair' is not defined`|单独运行片段时，是否写了 `from carry import Pair`|
|`ModuleNotFoundError: No module named 'carry'`|终端当前目录是否包含 carry.py 和 data_lab.py|
|`TypeError: unhashable type: 'list'`|集合元素要用 `(a,b)`，列表 `[a,b]` 不能直接当集合键|
|`'NoneType' object is not iterable`|是否写了 `rows = rng.shuffle(rows)`、`return rows.append(p)`，或漏写 return|
|`ValueError: empty range for randrange()`|检查起点数量，尤其是 carry 等于 width 时仍有 1 种起点|
|第 3 题一直重抽|检查种子是否在循环中重置、配额是否可达、used 和剩余计数是否正确更新|
|`NotImplementedError`|当前函数或它依赖的前一题仍有占位的 raise|

### 在项目目录下运行

|命令|目的|
|---|---|
|`python check.py 0`|仅检查内置工具和固定样例|
|`python check.py 1`|检查候选题。把 1 改成 2、3、4 可分题验收|
|`python data_lab.py --pair 12 5 --seed 42`|完成第 2 题后，生成一道最长链为 5 的 12 位加法题|
|`python data_lab.py`|完成第 4 题后预览各组配额|
|`python check.py`|依次检查全部题目，遇到错误停止|
|`python fit.py --demo --device cpu`|使用内置固定数据，四个函数没填也能跑|
|`python fit.py --quick --device cpu`|使用你的生成器做两轮小规模检查|
|`python fit.py --width 12 --cutoff 3 --epochs 50 --device cpu`|两组各正式训练 50 轮，保存到 runs 下的新目录|

命令行的 `--seed` 控制出题，`--model-seed` 控制模型初始化和洗牌，`--batch-size` 控制正式训练每批最多多少题。`--demo` 和 `--quick` 二选一，都会固定为两轮、每批 64 题。
