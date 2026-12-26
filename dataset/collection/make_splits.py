"""按训练时相同的规则（seed=42，验证集 20%，分层划分）生成 train.txt / val.txt。

用法（在 dataset/ 目录下）：
    python collection/make_splits.py

输出：
    splits/train.txt
    splits/val.txt
    counts.csv
每行是相对 dataset/ 根目录的图片路径，使用 / 分隔。
"""
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMG_ROOT = ROOT / "images"
LABELS = json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))["classes"]
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42
VAL_RATIO = 0.2


def main():
    rng = random.Random(SEED)
    train_rows, val_rows, stats = [], [], []

    for cls in sorted(LABELS, key=lambda c: c["index"]):
        name = cls["en"]
        files = sorted(
            p for p in (IMG_ROOT / name).rglob("*")
            if p.is_file() and p.suffix.lower() in EXTS
        )
        rels = [p.relative_to(ROOT).as_posix() for p in files]
        rng.shuffle(rels)

        n_val = max(1, int(round(len(rels) * VAL_RATIO))) if len(rels) > 1 else 0
        val = rels[:n_val]
        train = rels[n_val:]
        train_rows.extend(train)
        val_rows.extend(val)
        stats.append({
            "index": cls["index"], "zh": cls["zh"], "dir": name,
            "total": len(rels), "train": len(train), "val": len(val),
        })

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    (ROOT / "splits").mkdir(exist_ok=True)
    (ROOT / "splits" / "train.txt").write_text(
        "\n".join(train_rows) + "\n", encoding="utf-8")
    (ROOT / "splits" / "val.txt").write_text(
        "\n".join(val_rows) + "\n", encoding="utf-8")

    with open(ROOT / "counts.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["index", "zh", "dir", "total", "train", "val"])
        w.writeheader()
        w.writerows(stats)

    print(f"train={len(train_rows)}  val={len(val_rows)}  classes={len(stats)}")


if __name__ == "__main__":
    main()
