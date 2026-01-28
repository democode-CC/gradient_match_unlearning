# 机器学习模型遗忘（Unlearning）工程

本工程实现了基于 Grad-Match 和 HVP（Hessian Vector Product）分解的机器学习模型遗忘算法。该算法可以从已训练的模型中高效地"遗忘"指定数据，而无需重新训练整个模型。

## 📋 目录

- [环境要求](#环境要求)
- [安装依赖](#安装依赖)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
- [完整流程](#完整流程)
- [主要脚本说明](#主要脚本说明)
- [常见问题](#常见问题)
- [参考文档](#参考文档)

## 🔧 环境要求

- Python 3.8+
- PyTorch 1.8.0+
- CUDA（可选，用于 GPU 加速）

## 📦 安装依赖

### 方法 1: 使用 pip

```bash
cd sijing_unlearning
pip install -r requirements/requirements.txt
```

### 方法 2: 使用 conda

```bash
# 创建 conda 环境（可选）
conda create -n sijing_unlearning python=3.8
conda activate sijing_unlearning

# 安装 PyTorch（根据你的系统选择）
conda install pytorch torchvision torchtext cpuonly -c pytorch  # CPU 版本
# 或
conda install pytorch torchvision torchtext cudatoolkit=11.0 -c pytorch  # GPU 版本

# 安装其他依赖
pip install -r requirements/requirements.txt
```

## 📁 项目结构

```
sijing_unlearning/
├── README.md                    # 本文件
├── 代码文档.md                  # 详细代码文档
├── UNLEARNING_GUIDE.md          # 遗忘操作指南
├── requirements/                # 依赖文件
│   └── requirements.txt
├── configs/                     # 配置文件
│   └── SL/                      # 监督学习配置
├── cords/                       # 核心代码库
│   ├── selectionstrategies/    # 数据选择策略（GradMatch等）
│   ├── utils/                   # 工具函数
│   │   ├── models/             # 模型定义
│   │   └── data/               # 数据处理
├── examples/                    # 示例代码
├── sum_model_params.py          # 计算残差向量 r = b - Gw
├── hvp_decomposition.py         # HVP分解计算参数更新量 Δθ
├── apply_unlearning.py          # 执行遗忘操作
├── main_run_supervised_training.py  # 训练脚本（支持梯度记录）
└── validate_norms.py           # 验证工具
```

## 🚀 快速开始

### 完整流程示例

假设你已经有了：
- 训练好的模型：`results/model.pt`
- GradMatch 筛选结果：`gradmatch_results/param_grads_*.npy`
- 全量数据梯度：`full_dataset_gradients.pt`

执行遗忘的完整流程：

```bash
# 步骤 1: 计算残差向量 r = b - Gw
python sum_model_params.py \
    --checkpoint results/model.pt \
    --grad-dir gradmatch_results \
    --full-grad full_dataset_gradients.pt \
    --out-pt gradmatch_results/param_sum_minus_grad_sum.pt

# 步骤 2: HVP分解计算 Δθ（需要修改 hvp_decomposition.py 中的路径或使用 Python API）
# 见下方详细说明

# 步骤 3: 执行遗忘操作
python apply_unlearning.py \
    --model results/model.pt \
    --delta-theta gradmatch_results/hvp_results/delta_theta.pt \
    --output results/unlearned_model.pt
```

## 📖 完整流程

### 步骤 1: 数据筛选与梯度记录

使用 `main_run_supervised_training.py` 进行训练并记录梯度：

```bash
python main_run_supervised_training.py \
    --config_file configs/SL/config_gradmatchpb_cifar10_fixed.py \
    --results_dir results/
```

**输出：**
- 训练好的模型：`results/model.pt`
- 保留子集的梯度文件：`results/gradient_results/param_grads_*.npy`
- 验证集：`results/validset.pt`（用于 HVP 计算）

### 步骤 2: 计算残差向量 r

使用 `sum_model_params.py` 计算残差向量 `r = b - Gw`：

```bash
python sum_model_params.py \
    --checkpoint results/model.pt \
    --grad-dir gradmatch_results \
    --full-grad full_dataset_gradients.pt \
    --out-pt gradmatch_results/param_sum_minus_grad_sum.pt
```

**参数说明：**
- `--checkpoint, -c`: 模型检查点路径
- `--grad-dir, -g`: GradMatch 梯度目录（包含 `param_grads_*.npy` 文件）
- `--full-grad, -b`: 全量数据梯度文件路径（.pt 格式）
- `--out-pt`: 输出的残差向量文件路径

**输出：**
- `gradmatch_results/param_sum_minus_grad_sum.pt`: 残差向量 r（state_dict 格式）
- `gradmatch_results/hvp_cache/r.pt`: 扁平化的残差向量（供 HVP 使用）

**注意：** 如果还没有全量数据梯度文件，需要先计算。详见 [常见问题 Q1](#q1-如何获取全量数据的梯度)。

### 步骤 3: HVP分解计算 Δθ

使用 `hvp_decomposition.py` 计算参数更新量 Δθ。

#### 方法 A: 使用 Python API（推荐）

```python
from hvp_decomposition import HVPDecomposition, load_validation_dataloader
import torch

# 设置路径
model_path = "results/model.pt"
validset_path = "results/validset.pt"
gradmatch_dir = "gradmatch_results"
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 创建 HVP 分解器
hvp_decomposer = HVPDecomposition(model_path, device=device)

# 加载验证集数据
val_dataloader = load_validation_dataloader(validset_path, batch_size=32)

# 加载 G 矩阵和 r 向量
G, r = hvp_decomposer.load_gradmatch_data(gradmatch_dir)

# 运行 HVP 分解
results = hvp_decomposer.run_hvp_decomposition(
    val_dataloader, 
    G, 
    r, 
    damping=1e-4  # Tikhonov 正则化参数
)

# 结果已自动保存到 gradmatch_results/hvp_results/
# - delta_theta.pt: 扁平化的参数更新量
# - delta_theta_shaped.pt: 已恢复形状的参数更新量（推荐使用）
# - alpha.pt: 子空间系数向量
```

#### 方法 B: 修改 main 函数直接运行

编辑 `hvp_decomposition.py` 的 `main()` 函数，修改其中的路径：

```python
def main():
    model_path = "results/model.pt"  # 修改为你的模型路径
    validset_path = "results/validset.pt"  # 修改为你的验证集路径
    gradmatch_dir = "gradmatch_results"  # 修改为你的梯度目录
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # ... 其余代码保持不变
```

然后运行：

```bash
python hvp_decomposition.py
```

**输出：**
- `gradmatch_results/hvp_results/delta_theta.pt`: 扁平化的参数更新量
- `gradmatch_results/hvp_results/delta_theta_shaped.pt`: 已恢复形状的参数更新量（推荐）
- `gradmatch_results/hvp_results/alpha.pt`: 子空间系数向量

### 步骤 4: 执行遗忘操作 ⭐

使用 `apply_unlearning.py` 执行遗忘：

```bash
# 使用扁平化的 Δθ（会自动恢复形状）
python apply_unlearning.py \
    --model results/model.pt \
    --delta-theta gradmatch_results/hvp_results/delta_theta.pt \
    --output results/unlearned_model.pt

# 或使用已恢复形状的 Δθ（推荐，更快）
python apply_unlearning.py \
    --model results/model.pt \
    --delta-theta gradmatch_results/hvp_results/delta_theta_shaped.pt \
    --output results/unlearned_model.pt

# 跳过参数验证（如果确定参数格式正确）
python apply_unlearning.py \
    --model results/model.pt \
    --delta-theta gradmatch_results/hvp_results/delta_theta_shaped.pt \
    --output results/unlearned_model.pt \
    --no-verify
```

**参数说明：**
- `--model, -m`: 原始模型 checkpoint 路径
- `--delta-theta, -d`: 参数更新量 Δθ 文件路径
- `--output, -o`: 输出路径（遗忘后的模型）
- `--no-verify`: 跳过参数形状一致性验证

**输出：**
- `results/unlearned_model.pt`: 遗忘后的模型，参数为 `θ_unlearn = θ - Δθ`

### 步骤 5: 微调与验证（可选）

对遗忘后的模型进行微调以恢复性能：

```bash
python main_run_supervised_training.py \
    --config_file configs/SL/config_gradmatchpb_cifar10_fixed.py \
    --checkpoint results/unlearned_model.pt \
    --num_epochs 10
```

验证遗忘效果：
- 在保留数据上测试模型性能（应该保持良好）
- 在遗忘数据上测试模型性能（应该明显下降）

## 📝 主要脚本说明

### `sum_model_params.py`

计算残差向量 `r = b - Gw`，其中：
- `b`: 全量数据的梯度
- `Gw`: 保留子集梯度加权和

**使用方法：**
```bash
python sum_model_params.py \
    --checkpoint model.pt \
    --grad-dir gradmatch_results \
    --full-grad full_dataset_gradients.pt \
    --out-pt param_sum_minus_grad_sum.pt
```

### `hvp_decomposition.py`

实现 HVP 分解，计算参数更新量 `Δθ = Gα`，其中：
- `G`: 保留子集的梯度矩阵（d × k）
- `α`: 通过共轭梯度法求解的系数向量
- `r`: 残差向量

**核心类：**
- `HVPDecomposition`: HVP 分解主类
  - `hvp()`: 计算 Hessian 向量乘积
  - `run_hvp_decomposition()`: 执行完整的 HVP 分解流程
  - `load_gradmatch_data()`: 加载 GradMatch 数据

### `apply_unlearning.py`

执行遗忘操作：`θ_unlearn = θ - Δθ`

**使用方法：**
```bash
python apply_unlearning.py \
    --model model.pt \
    --delta-theta delta_theta.pt \
    --output unlearned_model.pt
```

**功能：**
- 自动识别 Δθ 格式（扁平化或已恢复形状）
- 验证参数一致性
- 计算并保存遗忘后的模型

### `main_run_supervised_training.py`

训练脚本，支持：
- 使用 GradMatch 进行数据子集筛选
- 记录保留子集的梯度
- 保存模型和验证集

### `validate_norms.py`

验证工具，用于检查各层参数和梯度的范数分布。

## ❓ 常见问题

### Q1: 如何获取全量数据的梯度？

如果还没有全量数据的梯度文件，需要先计算：

```python
import torch
from torch.utils.data import DataLoader
from cords.utils.models import ResNet18

# 加载模型
model = ResNet18(num_classes=10)
checkpoint = torch.load("results/model.pt", map_location="cpu")
if 'state_dict' in checkpoint:
    model.load_state_dict(checkpoint['state_dict'])
else:
    model.load_state_dict(checkpoint)
model.train()  # 需要梯度

# 加载全量数据集
full_dataset = ...  # 你的数据集
full_dataloader = DataLoader(full_dataset, batch_size=32, shuffle=False)

# 计算全量数据梯度
full_grads = {}
for name, param in model.named_parameters():
    if param.requires_grad:
        full_grads[name] = torch.zeros_like(param)

total_samples = 0
for inputs, targets in full_dataloader:
    outputs = model(inputs)
    loss = torch.nn.functional.cross_entropy(outputs, targets)
    loss.backward()
    
    batch_size = inputs.size(0)
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            full_grads[name] += param.grad * batch_size
    total_samples += batch_size
    
    model.zero_grad()

# 平均梯度
for name in full_grads:
    full_grads[name] /= total_samples

# 保存
torch.save({"state_dict": full_grads}, "full_dataset_gradients.pt")
```

### Q2: Δθ 是扁平化的还是已恢复形状的？

- **扁平化的**：是一个一维张量，需要模型来恢复形状
- **已恢复形状的**：是一个字典，键是参数名，值是参数张量

`apply_unlearning.py` 会自动识别格式，如果是扁平化的会自动恢复。推荐使用 `delta_theta_shaped.pt`（已恢复形状），速度更快。

### Q3: 遗忘后模型性能下降怎么办？

这是正常的，因为模型"忘记"了部分数据。可以：
1. 对遗忘后的模型进行微调
2. 调整遗忘参数（如 `damping`、`ridge` 等）
3. 检查数据筛选是否合理

### Q4: 如何验证遗忘效果？

1. **在保留数据上测试**：性能应该保持良好
2. **在遗忘数据上测试**：性能应该明显下降
3. **检查参数变化**：使用 `read_delta_theta.py` 查看参数变化

### Q5: 内存不足怎么办？

对于大型模型，`hvp_decomposition.py` 支持分块计算：
- 自动检测矩阵大小，超过 10GB 时切换到分块模式
- 使用 `mmap` 模式加载梯度文件，减少内存占用
- 结果会缓存到硬盘，支持断点续传

### Q6: 数值不稳定怎么办？

可以调整以下参数：
- `damping`: Tikhonov 正则化参数（默认 1e-4），增大可提高稳定性
- `ridge`: 额外的正则化项
- 使用 `float64` 精度进行计算（已在关键计算中启用）

## 📚 参考文档

- **代码文档**：`代码文档.md` - 详细的代码实现说明
- **遗忘指南**：`UNLEARNING_GUIDE.md` - 完整的遗忘操作指南
- **理论说明**：见 `hvp_decomposition.py` 和 `代码文档.md` 中的注释

## 🔬 算法原理

本工程实现的遗忘算法基于以下公式：

```
Δθ = G α = G(G^T H G)^{-1} G^T r
```

其中：
- `r = b - Gw`: 残差向量（全量数据梯度 - 保留子集梯度加权和）
- `G`: 保留子集的梯度矩阵（d × k，d 为参数数量，k 为子集大小）
- `H`: Hessian 矩阵（使用 HVP 算法计算，无需显式构建）
- `α`: 通过预条件共轭梯度法（PCG）求解的系数向量

遗忘后的模型参数：
```
θ_unlearn = θ - Δθ
```

## 📄 许可证

见 `LICENSE.txt` 文件。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

如有问题，请查看文档或提交 Issue。
