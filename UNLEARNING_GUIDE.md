# 机器学习遗忘（Unlearning）操作指南

本指南介绍如何使用本代码库执行机器学习模型的遗忘操作。

## 完整流程概览

遗忘操作的完整流程包括以下步骤：

```
1. 数据筛选与梯度记录
   ↓
2. 计算残差向量 r = b - Gw
   ↓
3. HVP分解计算参数更新量 Δθ
   ↓
4. 执行遗忘：θ_unlearn = θ - Δθ
   ↓
5. 微调与验证
```

## 详细步骤

### 步骤 1: 数据筛选与梯度记录

使用 `main_run_supervised_training.py` 进行训练并记录梯度：

```bash
python main_run_supervised_training.py \
    --config_file configs/SL/config_gradmatchpb_cifar10_fixed.py \
    --results_dir results/
```

这会生成：
- 训练好的模型：`results/model.pt`
- 保留子集的梯度文件：`results/gradient_results/param_grads_*.npy`

### 步骤 2: 计算残差向量 r

使用 `sum_model_params.py` 计算残差向量 `r = b - Gw`：

```bash
python sum_model_params.py \
    --checkpoint results/model.pt \
    --grad-dir results/gradient_results \
    --full-grad full_dataset_gradients.pt \
    --out-pt gradmatch_results/param_sum_minus_grad_sum.pt
```

**重要提示：**
- 需要提供全量数据的梯度文件 `full_dataset_gradients.pt`
- 如果还没有，需要先计算全量数据的梯度并保存

### 步骤 3: HVP分解计算 Δθ

使用 `hvp_decomposition.py` 计算参数更新量：

```python
from hvp_decomposition import HVPDecomposition
from torch.utils.data import DataLoader

# 加载模型和验证集
hvp_decomposer = HVPDecomposition("results/model.pt", device="cuda")
val_dataloader = load_validation_dataloader("results/validset.pt")

# 加载 G 和 r
G, r = hvp_decomposer.load_gradmatch_data("gradmatch_results")

# 计算 Δθ
results = hvp_decomposer.run_hvp_decomposition(
    val_dataloader, G, r, damping=1e-4
)

# 结果保存在 gradmatch_results/hvp_results/delta_theta.pt
```

### 步骤 4: 执行遗忘操作 ⭐

使用 `apply_unlearning.py` 执行遗忘：

```bash
# 如果 Δθ 是扁平化的（需要模型来恢复形状）
python apply_unlearning.py \
    --model results/model.pt \
    --delta-theta gradmatch_results/hvp_results/delta_theta.pt \
    --output results/unlearned_model.pt

# 如果 Δθ 已恢复形状（推荐）
python apply_unlearning.py \
    --model results/model.pt \
    --delta-theta gradmatch_results/hvp_results/delta_theta_shaped.pt \
    --output results/unlearned_model.pt
```

**输出：**
- `results/unlearned_model.pt`：遗忘后的模型，参数为 `θ_unlearn = θ - Δθ`

### 步骤 5: 微调与验证（可选）

对遗忘后的模型进行微调以恢复性能：

```python
# 使用遗忘后的模型继续训练
python main_run_supervised_training.py \
    --config_file configs/SL/config_gradmatchpb_cifar10_fixed.py \
    --checkpoint results/unlearned_model.pt \
    --num_epochs 10
```

验证遗忘效果：
- 在保留数据上测试模型性能（应该保持良好）
- 在遗忘数据上测试模型性能（应该下降）

## 快速开始示例

假设你已经完成了步骤 1-3，现在要执行遗忘：

```bash
# 1. 确保你有以下文件：
#    - results/model.pt（原始模型）
#    - gradmatch_results/hvp_results/delta_theta.pt（参数更新量）

# 2. 执行遗忘
python apply_unlearning.py \
    --model results/model.pt \
    --delta-theta gradmatch_results/hvp_results/delta_theta.pt \
    --output results/unlearned_model.pt

# 3. 检查输出
#    应该看到类似以下输出：
#    ============================================================
#    开始执行遗忘操作：θ_unlearn = θ - Δθ
#    ============================================================
#    
#    1. 加载原始模型参数: results/model.pt
#       找到 62 个可训练参数
#    
#    2. 加载参数更新量 Δθ: gradmatch_results/hvp_results/delta_theta.pt
#       检测到扁平化的 Δθ，正在恢复形状...
#       已恢复 Δθ 形状，共 62 个参数
#    
#    3. 验证参数一致性...
#       ✓ 参数一致性验证通过
#    
#    4. 计算遗忘后的参数: θ_unlearn = θ - Δθ
#       原始参数总范数: 123.456789
#       Δθ 总范数: 0.123456
#       遗忘后参数总范数: 123.333333
#       相对变化: -0.10%
#    
#    5. 保存遗忘后的模型: results/unlearned_model.pt
#       ✓ 已保存到: results/unlearned_model.pt
#    
#    ============================================================
#    遗忘操作完成！
#    ============================================================
```

## 常见问题

### Q1: 如何获取全量数据的梯度？

如果还没有全量数据的梯度文件，需要：

1. 加载训练好的模型
2. 在模型上对全量数据集计算损失
3. 反向传播得到梯度
4. 保存为 `.pt` 文件（格式与模型 checkpoint 相同）

示例代码：

```python
import torch
from torch.utils.data import DataLoader
from cords.utils.models import ResNet18

# 加载模型
model = ResNet18(num_classes=10)
checkpoint = torch.load("results/model.pt", map_location="cpu")
model.load_state_dict(checkpoint["state_dict"])
model.eval()

# 加载全量数据集
full_dataset = ...  # 你的数据集
full_dataloader = DataLoader(full_dataset, batch_size=32, shuffle=False)

# 计算全量数据梯度
model.train()  # 需要梯度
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

`apply_unlearning.py` 会自动识别格式，如果是扁平化的会自动恢复。

### Q3: 遗忘后模型性能下降怎么办？

这是正常的，因为模型"忘记"了部分数据。可以：
1. 对遗忘后的模型进行微调
2. 调整遗忘参数（如 damping、ridge 等）
3. 检查数据筛选是否合理

### Q4: 如何验证遗忘效果？

1. **在保留数据上测试**：性能应该保持良好
2. **在遗忘数据上测试**：性能应该明显下降
3. **检查参数变化**：使用 `read_delta_theta.py` 查看参数变化

## 文件说明

- `apply_unlearning.py`：执行遗忘操作的主脚本
- `sum_model_params.py`：计算残差向量 r
- `hvp_decomposition.py`：HVP分解计算 Δθ
- `read_delta_theta.py`：读取和验证 Δθ
- `main_run_supervised_training.py`：训练和梯度记录

## 注意事项

1. **备份原始模型**：在执行遗忘前，建议备份原始模型
2. **参数一致性**：确保所有参数名称和形状匹配
3. **数值稳定性**：如果遇到数值问题，可以调整 damping 和 ridge 参数
4. **内存管理**：对于大型模型，使用分块计算策略

## 参考

- 代码文档：`代码文档.md`
- HVP分解理论：见 `hvp_decomposition.py` 中的注释
