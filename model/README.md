# 模型说明与运行环境配置

本文件夹包含项目训练好的 **两个 ResNet50 模型参数**、类别与热量表、模型结构信息，以及一个不依赖项目其他源码的推理示例。

## 1. 文件清单

| 文件 | 说明 | 大小 |
|---|---|---:|
| `best.pt` | 西餐模型权重：Food-101，101 类，输入 224×224 | 约 90.8 MB |
| `class_meta.json` | 西餐模型类别表（编号、英文名、中文名、每 100g 热量） | 小文件 |
| `model_info.json` | 西餐模型结构、输入尺寸、归一化参数、Top-1 记录 | 小文件 |
| `chinese.pt` | 中餐模型权重：自采中餐数据，73 类，输入 **160×160** | 约 90.6 MB |
| `class_meta_chinese.json` | 中餐模型类别表（含分组与热量） | 小文件 |
| `model_info_chinese.json` | 中餐模型结构、输入尺寸、归一化参数、Top-1 记录 | 小文件 |
| `predict_example.py` | 最小 PyTorch 推理示例 | 小文件 |
| `requirements.txt` | 直接依赖及已验证版本 | 小文件 |
| `requirements-full-lock.txt` | 当次训练/推理虚拟环境的完整依赖冻结 | 文本 |
| `SHA256SUMS.txt` | 两个 `.pt` 权重的 SHA-256 校验值 | 文本 |

权重校验值：

```text
0257916f680a0c5e30a56c88b913930f99a15c1f1b84fd742d48da4178504cfb  best.pt
ec3849dc7fc20f7f3d18e1112f66f2d7928d289645932e2dfc26e5322d3c8507  chinese.pt
```

## 2. 模型指标

| 模型 | 类别数 | 验证集规模 | 输入尺寸 | Top-1 | Top-5 |
|---|---:|---:|---:|---:|---:|
| 西餐模型 `best.pt` | 101 | 25,250（Food-101 官方测试集，TTA 评估） | 224×224 | **89.38%** | **98.09%** |
| 中餐模型 `chinese.pt` | 73 | 4,636（自采数据 20% 分层验证集） | **160×160** | **79.04%** | **94.79%** |

说明：`model_info.json` 中的 `best_top1=0.8812` 是训练过程中未开启 TTA 的验证记录；最终使用水平翻转 TTA 在 Food-101 全量测试集上复评得到 Top-1 89.38%。两个模型的指标均来自各自的网络图片数据划分；手机实拍、多菜餐盘和暗光场景会有明显域差异。

## 3. 运行环境

已验证环境：

- Windows 11 + PowerShell
- Python **3.11.9**
- PyTorch **2.9.0+cpu**
- torchvision **0.24.0+cpu**
- NumPy **2.4.6**
- Pillow **13.0.0**

### 3.1 使用 venv 安装（CPU）

在本文件夹（`model/`）打开 PowerShell：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果 PowerShell 禁止执行 `Activate.ps1`，可以不激活，直接使用：

```powershell
.\.venv\Scripts\python.exe predict_example.py --image 你的图片.jpg
```

### 3.2 有 NVIDIA GPU 时

可按 <https://pytorch.org/get-started/locally/> 选择对应 CUDA 版本的 `torch`、`torchvision`。模型结构和权重完全相同，GPU 环境下推理速度更快。

### 3.3 校验权重完整性

```powershell
Get-FileHash .\best.pt, .\chinese.pt -Algorithm SHA256
```

将输出与 `SHA256SUMS.txt` 对比。

## 4. 推理示例

```powershell
# 中餐模型（默认）
python predict_example.py --image test.jpg --grams 250

# 西餐模型
python predict_example.py --ckpt best.pt --image steak.jpg --grams 250
```

输出示例：

```text
模型：chinese.pt（输入 160×160）
1. 汉堡       95.73%  250 kcal/100g；250g ≈ 625 kcal
2. 肉夹馍      0.37%  280 kcal/100g
...
```

每个 checkpoint 内已保存：

- `state_dict`：模型参数；
- `arch`：`resnet50`；
- `img_size`：输入边长；
- `class_meta`：类别编号、中文名和热量表；
- `best_top1`、`epoch`、训练参数等记录。

## 5. 输入预处理（必须与训练一致）

两个模型都使用 RGB、NCHW、ImageNet 归一化：

```text
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

缩放与裁剪规则：

1. 短边缩放到 `img_size × 256 / 224`：
   - 西餐模型 `img_size=224`，短边缩放到 **256**；
   - 中餐模型 `img_size=160`，短边缩放到 **182**；
2. 从中心裁剪 `img_size × img_size`；
3. 像素除以 255，再做标准化；
4. 模型输出维度分别为 `101` 和 `73`，输出下标直接对应各自的 `class_meta*.json`，**不要按名称重新排序**。

不能把任意长宽比的图片直接拉伸 resize 成正方形，否则菜品形状变形，准确率会明显下降。

## 6. 热量计算

类别表中的 `kcal_per_100g` 为每 100 克估算热量。单份热量：

```text
总热量(kcal) = kcal_per_100g × 份量(g) ÷ 100
```

## 7. 双模型融合建议

两个模型的 softmax 概率分别在 101 类和 73 类空间内归一化，**分值不能直接横向比较**。在中餐验证图上，西餐模型曾出现“错误但高置信”的情况，因此不建议简单采用“谁概率高选谁”。

可用策略：

- 默认结果使用中餐模型 Top-1；
- 将两个模型的 Top-K 候选按菜名去重合并；
- 前端允许用户点选正确候选，并按所选类别的热量表和份量重新计算；
- 最高置信度低于阈值（例如 0.5）时提示“没把握，请选择候选”。

## 8. 其他说明

- 本文件夹只存放训练参数、类别表、环境说明和最小推理代码；完整训练/评估/网页源码在课程提交包的算法实现文档与项目源码中说明。
- 若需要 ONNX 版本，可由项目中的 `src/export_onnx.py` 从对应 `.pt` 导出；本仓库为避免二进制体积过大，未重复存放 ONNX。
