# TinyAdd 02 · 指定进位链，生成加法题

**这次只写 `data_lab.py`。** 第一个目标是让程序生成一道 12 位、最长进位链恰好为 5 的加法题。第二个目标是用你出的题，比较两组模型在没见过的加法题上的表现。

从仓库根目录进入 `carry/` 再运行下面的命令。出题和检查只依赖 Python 标准库，训练需要 PyTorch，CPU 即可。这里已经提供可变位宽的模型和训练代码，不需要复制第一阶段的文件。

## 先看一遍终点

```sh
python check.py 0
python fit.py --demo --device cpu
```

第一条检查内置判题器和演示数据。第二条读取 demo.csv，跳过四个空函数，两组各跑两轮，输出报告。小样本分数只用来确认流程。

## 你来写的部分

打开 `data_lab.py`，按编号把最后的 `raise NotImplementedError(...)` 换成你的实现。函数上方是输入、输出和样例，函数内是步骤提示。卡住时看 [分步提示](GUIDE.md) 或 [接口速查](API.md)。

|顺序|函数|这一步做什么|自测|
|---|---|---|---|
|1|`propose`|在二进制的指定位置造出一条链，允许其他位置出现更长的链|`python check.py 1`|
|2|`generate_pair`|只接受最长链恰好等于目标值的候选题|`python check.py 2`|
|3|`generate_dataset`|按链长配额抽题，去掉重复和交换加数后的重复|`python check.py 3`|
|4|`make_splits`|构造短链组、混合组、共用验证集和共用测试集|`python check.py 4`|

第 2 题完成后就能在终端出题。换一个 seed 可以换一道题。

```sh
python data_lab.py --pair 12 5 --seed 42
```

第 4 题完成后依次试下面的命令。最后一条会启动两次正式训练。

```sh
python check.py
python data_lab.py
python fit.py --quick --device cpu
python fit.py --device cpu --epochs 50
```

`--quick` 用你写的生成器，每组 256 题、两轮。正式训练默认每批 256 题，Adam 学习率 0.001。每轮实时打印训练损失和验证准确率，末轮保存并重载一次。没有按测试集挑选模型。

## 实验设计

问题是把四分之一的短链训练题换成长链题，模型在留出的长链题上能提高多少，同时会不会损失短链准确率。

默认位宽 w=12，短链上限 k=3。C 计入产生进位的第一列。C=12 的答案恒为 4096，因此两组训练和验证均排除这一层，测试时单列。

|集合|默认题数|组成|
|---|---:|---|
|short 训练|32768|24576 道共同短链题，再加 8192 道短链题|
|mixed 训练|32768|同一批 24576 道共同短链题，再加 8192 道 C=4～11 的题|
|valid|2048|两组共用，C=0～3 各 512 道|
|test 短链|512|C=0～3 各 128 道|
|test 长链|1024|C=4～11 各 128 道，主要比较这一行|
|test 边界|128|C=12，仅作诊断|

两组从相同初始化开始，各自使用新优化器。共同题有意重合，其余题库按无序对隔离。测试集按链长定额取样，和从所有加法题中均匀抽题得到的分布不同。报告中的差值是 mixed 减 short 的整题准确率，单位为百分点。

## 看结果

每次创建一个新的 `runs/` 子目录。先打开 `observations.md`，看 long 行，再按 C 展开看。short 行和 long 行指测试题类型，两列模型名称 short、mixed 指训练方式。

- `summary.csv` 保存测试题数、逐位准确率、整题准确率和两模型的差值。
- `distribution.csv` 和 `pairs.csv` 保存配额核对表与每一道实际题目。
- `*_history.csv` 和 `*_errors.csv` 保存训练曲线、错题、预测的整数与错位掩码。掩码高位在左，1 表示该位错了。
- `config.json` 记录参数，两个 .pt 文件分别保存模型权重。重载时根据本次位宽重建网络。

## 之后再改变量

```sh
python fit.py --width 12 --cutoff 5 --epochs 50 --seed 42 --model-seed 42
python fit.py --width 16 --cutoff 3 --epochs 50 --seed 42 --model-seed 42
```

`--width` 支持 8～16，`--cutoff` 在 0 到 w−2 之间。不同参数下配额可能随容量缩小，先查 distribution.csv。更改位宽会重新构建模型和训练，无法据此断言同一个模型能跨位宽泛化。固定数据种子，只改模型种子可观察初始化和洗牌的影响。

## 文件分工

- `data_lab.py` 是练习区。`carry.py` 提供链长判定、抽样校正、容量和配额。`audit.py` 用另一种算法检查数据。`check.py` 是逐题自测。
- [student.py](student.py) 提供编码、模型、单轮训练和判分。输入、输出随位宽调整。
- [fit.py](fit.py) 负责训练两组模型、保存与重载权重、按进位链长生成报告。

完成后可以看 [参考实现](../solutions/README.md)，或去 [第三阶段](../scale/README.md) 比较题量和训练步数。
