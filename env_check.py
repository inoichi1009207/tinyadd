"""不读 student.py。检查 CPU 和可选 CUDA；临时模型随测试删除。"""

import sys
import platform
from pathlib import Path
import tempfile


def smoke(dev):
    from torch import nn
    from torch.utils.data import TensorDataset, DataLoader

    ds = TensorDataset(torch.randn(5, 3), torch.ones(5, 2))
    loader = DataLoader(ds, batch_size=3, num_workers=0)
    net = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    # 仅验证一个极小模型的接口，使用与作业不同的尺寸和数据。
    x, y = next(iter(loader))
    x, y = x.to(dev), y.to(dev)
    before = net[-1].bias.detach().clone()
    loss = nn.BCEWithLogitsLoss()(net(x), y)
    loss.backward()
    if not torch.isfinite(loss).item() or not all(
        p.grad is not None and torch.isfinite(p.grad).all().item() for p in net.parameters()
    ):
        raise RuntimeError("non-finite loss or invalid gradients")
    opt.step()
    if torch.equal(before, net[-1].bias):
        raise RuntimeError("parameters unchanged")
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as root:
        path = Path(root) / "smoke.pt"
        torch.save(net.state_dict(), path)
        again = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).to(dev)
        again.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
        with torch.no_grad():
            torch.testing.assert_close(again(x), net(x))
    print(dev, "PASS: DataLoader, forward, BCE, backward, Adam, checkpoint round trip")


if __name__ == "__main__":
    print("Python:", sys.executable, platform.python_version())
    print("System:", platform.system(), platform.machine())
    if sys.version_info < (3, 10):
        sys.exit("Use a Python >= 3.10 environment with compatible PyTorch.")
    if not __debug__:
        sys.exit("Run without -O or PYTHONOPTIMIZE.")
    import torch

    print("torch:", torch.__version__, torch.__file__)
    torch.manual_seed(123)
    torch.set_num_threads(2)
    smoke("cpu")
    print("CUDA build:", torch.version.cuda)
    try:
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
            smoke("cuda")
        else:
            print("cuda SKIP: CPU works.")
    except Exception as e:
        print("cuda FAIL (optional):", repr(e))
        print("Use --device cpu.")
