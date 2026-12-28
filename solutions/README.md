# 参考实现

建议先按练习目录里的步骤写。需要对照时，找和自己正在写的函数同名的实现即可。

- [basics/student.py](basics/student.py) 包含位编码、网络、单轮训练、判分和选做的链长计算。
- [basics/fit.py](basics/fit.py) 包含数据集、加载器、初始化、评估、权重保存与完整训练循环。
- [carry/data_lab.py](carry/data_lab.py) 包含候选题、精确链长采样、去重与数据划分。

这里仅存放练习区需要补全的文件。公共的判题器、数据划分和报告工具仍在各阶段目录。在仓库根目录运行 [reference.py](../reference.py)，它会把同一阶段的文件复制到临时目录，用参考实现替换临时副本中的练习文件。不会改动你的源文件。

```bash
python reference.py basics --check
python reference.py carry --check
python reference.py basics --quick --device cpu
python reference.py carry --quick --device cpu
```

前两条检查参考实现。检查自己的答案时，在 `basics/` 运行 `python lab_check.py`，在 `carry/` 运行 `python check.py`。
