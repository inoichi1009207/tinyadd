"""将原始计数整理成跨种子均值和泛化矩阵。"""

from design import ROOT, WORK, SEEDS, DOSES, quotas
from evaluate import save
from statistics import mean
import csv
import numpy as np

OUT = ROOT / "results"


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def collect():
    OUT.mkdir(exist_ok=True)
    data = np.load(WORK / "sets.npz")
    labels = [f"k{k}" for k in range(12)] + [f"d{n}" for n in DOSES]
    raw = []
    scores = {}
    for tag in labels:
        for seed in SEEDS:
            group = read(WORK / f"{tag}_{seed}.csv")
            assert len(group) == 13
            for c, row in enumerate(group):
                assert (row["model"], int(row["seed"]), int(row["C"])) == (tag, seed, c)
                n = int(row["n"])
                assert n == len(data[f"test{c}"]) and 0 <= int(row["exact"]) <= n
                scores[tag, seed, c] = int(row["exact"]) / n
                raw.append(row)
    save(OUT / "counts.csv", raw)
    for label in ["positions", "probe"]:
        save(
            OUT / f"{label}.csv", [r for seed in SEEDS for r in read(WORK / f"{label}_{seed}.csv")]
        )
    save(OUT / "shorten.csv", read(WORK / "shorten.csv"))

    def results(tag):
        return {
            f"C{c}": round(100 * mean(scores[tag, seed, c] for seed in SEEDS), 6) for c in range(13)
        }

    grid = [dict(cutoff=k, **results(f"k{k}")) for k in range(12)]
    save(OUT / "matrix.csv", grid)
    save(OUT / "dose.csv", [dict(new_C6=n, **results(f"d{n}")) for n in DOSES])
    plan = [dict(group=f"k{k}", **{f"C{c}": v for c, v in enumerate(quotas(k))}) for k in range(12)]
    plan.append(dict(group="test", **{f"C{c}": len(data[f"test{c}"]) for c in range(13)}))
    save(OUT / "plan.csv", plan)
    profile = []
    for c in range(13):
        ids = data[f"test{c}"]
        sums = (ids >> 12) + (ids & 4095)
        freq = np.bincount(sums)
        profile.append(
            dict(
                C=c,
                n=len(ids),
                distinct_sums=np.count_nonzero(freq),
                modal_sum=int(freq.argmax()),
                modal_pct=round(100 * freq.max() / len(ids), 6),
            )
        )
    save(OUT / "profile.csv", profile)
    draw(grid)


def draw(grid):
    """SVG 只依赖标准库。边框标出首次超出训练上限的一列。"""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1340" height="910" viewBox="0 0 1340 910" role="img" aria-labelledby="title desc">',
        '<title id="title">TinyAdd 进位链泛化矩阵</title>',
        '<desc id="desc">每行是一个训练上限，每列为测试链长，数值是跨三个模型种子的平均整题正确率。橙框标记训练上限的下一列。</desc>',
        '<rect width="1340" height="910" fill="#fff"/>',
        '<g font-family="Inter, Arial, Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
    ]

    def text(x, y, label, size=18, color="#152f3d", weight=500, anchor="middle"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{label}</text>'
        )

    text(43, 51, "TinyAdd   /   进位链泛化矩阵", 31, weight=700, anchor="start")
    text(
        43,
        88,
        "每格为整题正确率（%）   ·   12 位加法   ·   每组 49,152 道训练题   ·   3 个模型种子取平均",
        19,
        "#476275",
        anchor="start",
    )
    text(69, 146, "上限 k", 18, weight=700)
    for c in range(13):
        text(163 + 91 * c, 146, f"C={c}" + ("*" if c == 12 else ""), 17, weight=700)
    for k, row in enumerate(grid):
        y = 162 + 52 * k
        text(68, y + 31, str(k), 20, weight=700)
        for c in range(13):
            v = row[f"C{c}"]
            fill = (
                "#edf2f6"
                if v == 0
                else "#dcecee"
                if v < 1
                else "#bfe5e6"
                if v < 10
                else "#94d5d0"
                if v < 30
                else "#63c3b7"
                if v < 60
                else "#208a84"
                if v < 90
                else "#116b69"
                if v < 99
                else "#084e54"
            )
            ink = "#fff" if v >= 60 else "#113948"
            border = ' stroke="#e57423" stroke-width="3.5"' if c == k + 1 else ""
            x = 120 + 91 * c
            svg.append(
                f'<rect x="{x}" y="{y}" width="86" height="47" rx="5" fill="{fill}"{border}/>'
            )
            number = (
                "0"
                if v == 0
                else "100"
                if v == 100
                else "&lt;0.1"
                if v < 0.1
                else "&gt;99.9"
                if v > 99.9
                else f"{v:.1f}"
            )
            text(x + 43, y + 30, number, 17, ink, 600 if c == k + 1 else 500)
    svg.append(
        '<rect x="44" y="815" width="27" height="20" fill="#fff" rx="3" stroke="#e57423" stroke-width="3"/>'
    )
    text(87, 832, "C = k + 1，首次超出训练范围", 18, anchor="start")
    text(
        44,
        872,
        "颜色越深，正确率越高。0 和 100 表示本次测试确实全错或全对。   * C=12 的答案固定为 4096，单独解读。",
        18,
        "#476275",
        anchor="start",
    )
    svg.append("</g></svg>")
    (OUT / "matrix.svg").write_text("\n".join(svg) + "\n", encoding="utf8")


if __name__ == "__main__":
    collect()
