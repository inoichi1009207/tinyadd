"""把每个种子的整题答对数按条件取平均，结果以百分数表示。"""

import csv
from pathlib import Path
from collections import defaultdict
import sys

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
data = defaultdict(list)
with (folder / "scores.csv").open(newline="") as f:
    for r in csv.DictReader(f):
        data[r["group"], int(r["steps"]), int(r["scale"]), int(r["epochs"])].append(r)
with (folder / "summary.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "group",
            "steps",
            "scale",
            "epochs",
            "n_seeds",
            "C0-5_pct",
            "C6_pct",
            "C7-11_pct",
            "C6-11_pct",
            "C12_pct",
        ]
    )
    for key, rows in sorted(data.items()):

        def rate(lo, hi):
            n = sum(int(r[f"ok_{k}"]) for k in range(lo, hi + 1) for r in rows)
            return f"{100 * n / (len(rows) * (hi - lo + 1) * 128):.2f}"

        w.writerow(
            [*key, len(rows), rate(0, 5), rate(6, 6), rate(7, 11), rate(6, 11), rate(12, 12)]
        )
