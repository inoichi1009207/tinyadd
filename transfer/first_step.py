"""从同一检查点取出各分支首批题，单独比较一次 Adam 更新。"""

import numpy as np
import torch
from design import ROOT, WORK, SEEDS
from evaluate import encode, predict, answer, save
from locality import datasets, curricula
from train import features, model_and_opt


def norm(tensors):
    return torch.cat([t.flatten() for t in tensors]).norm().item()


def main():
    torch.set_num_threads(1)
    pool, test, _, _ = datasets(np.load(WORK / "sets.npz"))
    x_test = encode(test["short"])
    y_test = answer(test["short"])
    rows = []
    for seed in SEEDS:
        path = WORK / f"k5_{seed}.pt"
        ref, _ = model_and_opt(seed)
        ref.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
        ref.eval()
        original = predict(ref, x_test)
        plans = curricula(pool, ref)
        ix = torch.randperm(8192, generator=torch.Generator().manual_seed(6100 + seed))[:256]
        for arm in ("old", "only", "paired"):
            x, y = features(torch.tensor(plans[arm], dtype=torch.long)[ix])
            for history, lr in [("keep", 0.001), ("reset", 0.001), ("keep", 0.0001)]:
                m, opt = model_and_opt(seed)
                state = torch.load(path, weights_only=True, map_location="cpu")
                m.load_state_dict(state["model"])
                if history == "keep":
                    opt.load_state_dict(state["adam"])
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad()
                z = m(x)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
                loss.backward()
                grad = norm(p.grad for p in m.parameters())
                opt.step()
                step = norm(
                    p.detach() - q.detach() for p, q in zip(m.parameters(), ref.parameters())
                )
                pred = predict(m.eval(), x_test)
                rows.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        history=history,
                        lr=lr,
                        loss=loss.item(),
                        grad_norm=grad,
                        step_norm=step,
                        short_n=len(pred),
                        short_ok=int((pred == y_test).sum()),
                        changed=int((original != pred).sum()),
                    )
                )
    save(ROOT / "results/first_step.csv", rows)


if __name__ == "__main__":
    main()
