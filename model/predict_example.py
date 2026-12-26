"""模型文件夹内的最小 PyTorch 推理示例（不依赖项目 src/）。

用法：
    python predict_example.py --image 某道菜.jpg
    python predict_example.py --ckpt best.pt --image 牛排.jpg --grams 250

注意：
- chinese.pt 输入 160×160；best.pt 输入 224×224。脚本会从 checkpoint 读取尺寸。
- 预处理必须是「短边缩放 → 中心裁剪 → ImageNet 标准化」，不能直接把图片压成正方形。
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_model(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    classes = ck.get("class_meta")
    if classes is None:
        meta_path = ckpt_path.parent / (
            "class_meta_chinese.json" if "chinese" in ckpt_path.name else "class_meta.json"
        )
        classes = json.loads(meta_path.read_text(encoding="utf-8"))
    img_size = ck.get("img_size", 224)

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    state = ck.get("state_dict", ck)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model, classes, img_size


def build_transform(img_size: int):
    resize_short = int(img_size * 256 / 224)
    return transforms.Compose([
        transforms.Resize(resize_short),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="chinese.pt")
    ap.add_argument("--image", required=True)
    ap.add_argument("--grams", type=float, default=250)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    model, classes, img_size = load_model(ckpt_path)
    img = Image.open(args.image).convert("RGB")
    x = build_transform(img_size)(img).unsqueeze(0)

    with torch.no_grad():
        prob = model(x).softmax(1)[0]
    top = prob.topk(min(args.topk, len(classes)))

    print(f"模型：{ckpt_path.name}（输入 {img_size}×{img_size}）")
    for rank, (score, idx) in enumerate(zip(top.values.tolist(), top.indices.tolist()), 1):
        c = classes[idx]
        kcal100 = c.get("kcal_per_100g")
        kcal = kcal100 * args.grams / 100 if kcal100 is not None else None
        extra = f"  {kcal100} kcal/100g" if kcal100 is not None else ""
        if rank == 1 and kcal is not None:
            extra += f"；{args.grams:g}g ≈ {kcal:.0f} kcal"
        print(f"{rank}. {c['zh']:<8} {score*100:5.2f}%{extra}")


if __name__ == "__main__":
    main()
