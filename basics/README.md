# TinyAdd ｜ 自己写完一次 PyTorch 训练

**编辑两个文件，检查只用一条命令。** 在 `student.py` 和 `fit.py` 所在目录运行 `python lab_check.py`。每次保存后重跑，按第一处未通过的提示继续。下面的顺序与它的检查顺序一致。

先看 [START.md](START.md) 中的 5 + 3。两个加数各占 8 位，答案占 9 位。第一步在 [student.py](student.py) 写 `bits`。遇到表中 A、B、C2、E2、F、G 时切换到 [fit.py](fit.py)。

## 实现顺序

| 阶段 | 文件 | 依次填写 | 做对后能看到什么 |
|---|---|---|---|
| 0 | `student.py` | `bits` → `make_example` | 5+3 的输入长度 16，标签长度 9，只有下标 3 为 1 |
| A | `fit.py` | `AdditionDataset.__init__` → `__len__` → `__getitem__` | `ds[0]` 给出形状 [16]、[9] 的两个 float32 张量 |
| B | `fit.py` | `make_loader` | 三题按每批两题分，输入形状依次为 [2,16]、[1,16] |
| C1 | `student.py` | `build_model` | 两题输入 [2,16]，输出 [2,9]，共 19,849 个参数 |
| C2 | `fit.py` | `setup` | 网络、BCEWithLogitsLoss、绑定该网络的 Adam |
| D | `student.py` | `train_epoch` | 每批更新一次，返回按题数加权的整轮平均损失 |
| E1 | `student.py` | `counts` | 得到一批中的正确位数、全对题数，均为整数 |
| E2 | `fit.py` | `evaluate` | 关闭梯度记录，跨批累计，返回两项准确率 |
| F | `fit.py` | `roundtrip` | 用保存的状态重建新模型，前后分数一致 |
| G | `fit.py` | `fit` | 初始化一次，每轮训练再验证，重载后测试一次 |

合计 13 个函数或方法。0 和 A 各包含多个函数，单独完成其中一项时，同组下一项仍可能提示未实现。替换对应的 `raise NotImplementedError(...)`，保留函数签名。**不用改 main()，不用在两个文件里各写一份相同的函数。**

## 三条命令

在当前项目目录，使用装有 PyTorch 的同一个 Python 解释器。

```sh
python lab_check.py
python fit.py --quick
python fit.py
```

1. 第一条用于边写边查。它只跑小样例，最后一关会跑两轮极小训练。自测全部通过再执行后两条。
2. 第二条检查真实数据流程，257 道训练题、每批最多 64 题、2 轮。看是否完成 10 次更新和保存。准确率暂时不重要。
3. 第三条正式训练 20 轮。默认有可用 CUDA 就用显卡，启动时检查设备行。强制用显卡可执行 `python fit.py --device cuda`。默认在训练结束时汇总打印。

每次训练会在当前目录的 `runs/` 下生成一个带时间戳的子目录。检查 `model.pt`、`history.csv`、`test.csv`。第一阶段以拿到两项测试准确率为目标。想观察后续变化可以执行 `python fit.py --epochs 50`。

## 文档怎么用

- [START.md](START.md) 通过一道 5+3 说明两份代码如何配合，适合第一次读。
- [TRAIN.md](TRAIN.md) 给出 0、A 至 G 各阶段的做法、手算样例和自测要点。卡在哪步就读哪节。
- [API.md](API.md) 按同一顺序列接口、形状、返回值和常见错误。

## 看单题样例

`python examples.py 4` 展示如何手算两个批次的梯度和损失。写完 D 后运行 `python examples.py 4 --mine`，让你的训练函数处理相同的例子。题号 1～5 分别对应位编码、单条样本、模型、单轮训练和判分。

**选做**　想提前理解进位链，可以补完 `student.py` 的 `longest_carry`，用 `python check.py 6` 检查。进入 [第二阶段](../carry/README.md) 不依赖这一题。

需要核对答案时可以查看 [参考实现](../solutions/README.md)。
