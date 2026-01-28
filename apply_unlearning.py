#!/usr/bin/env python3
"""
执行遗忘操作：θ_unlearn = θ - Δθ

该脚本将：
1. 加载原始模型参数 θ（从 model.pt）
2. 加载参数更新量 Δθ（从 delta_theta.pt 或 delta_theta_shaped.pt）
3. 计算遗忘后的参数：θ_unlearn = θ - Δθ
4. 保存遗忘后的模型

使用方法:
    python apply_unlearning.py --model model.pt --delta-theta delta_theta.pt --output unlearned_model.pt
"""

import os
import torch
import torch.nn as nn
import argparse
import sys
from typing import Dict, Optional
from cords.utils.models.resnet import ResNet18


def canonical_param_name(name: str) -> str:
    """统一参数名，去掉常见前缀"""
    for prefix in ("module.", "model.", "net."):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def load_checkpoint_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    """
    加载 checkpoint 并返回 state_dict（兼容 {'state_dict': ...} 与直接 state_dict）
    """
    try:
        obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(checkpoint_path, map_location="cpu")
    
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"]
    elif isinstance(obj, dict):
        # 可能是直接的 state_dict
        return obj
    else:
        raise ValueError(f"无法从文件中提取 state_dict，文件类型: {type(obj)}")


def collect_trainable_params(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    仅收集浮点类型的 weight/bias 参数，并做 canonical 命名
    返回：{canonical_name: tensor(cpu)}
    """
    results: Dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor) or not tensor.dtype.is_floating_point:
            continue
        base_name = name.split(".")[-1]
        if base_name not in ("weight", "bias"):
            continue
        cname = canonical_param_name(name)
        results[cname] = tensor.detach().cpu()
    return results


def load_model_for_shapes(model_path: str, device: str = "cpu") -> nn.Module:
    """加载模型以获取参数形状"""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = ResNet18(num_classes=10)
    # 适配 CIFAR-10 的输入尺寸
    model.conv1 = nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
    model.maxpool = nn.Identity()
    
    # 加载权重
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model


def get_param_shapes_and_names(model: nn.Module):
    """获取模型的可训练参数形状和名称"""
    shapes = []
    names = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            shapes.append(p.shape)
            names.append(name)
    return shapes, names


def unflatten_to_shapes(flat: torch.Tensor, shapes):
    """将扁平化的张量恢复为原始形状列表"""
    flat = flat.view(-1)
    parts = []
    idx = 0
    total = flat.numel()
    for s in shapes:
        n = 1
        for d in s:
            n *= d
        end = idx + n
        if end > total:
            raise ValueError(f"Δθ长度不足以恢复形状，需 {end} 实际 {total}")
        parts.append(flat[idx:end].reshape(s))
        idx = end
    if idx != total:
        print(f"警告：还有 {total - idx} 个多余元素，未用于形状恢复")
    return parts


def load_delta_theta(delta_path: str, model_path: Optional[str] = None) -> Dict[str, torch.Tensor]:
    """
    加载 Δθ，支持两种格式：
    1. 扁平化的张量（需要 model_path 来恢复形状）
    2. 已恢复形状的字典（state_dict 格式）
    """
    obj = torch.load(delta_path, map_location="cpu", weights_only=False)
    
    # 如果是字典且包含 state_dict，提取 state_dict
    if isinstance(obj, dict) and "state_dict" in obj:
        delta_dict = obj["state_dict"]
    elif isinstance(obj, dict):
        # 检查是否是已恢复形状的字典格式
        if all(isinstance(v, torch.Tensor) for v in obj.values()):
            delta_dict = obj
        else:
            # 可能是包含 "delta_theta" 键的字典
            if "delta_theta" in obj:
                delta_flat = obj["delta_theta"]
            else:
                raise ValueError(f"无法从文件中提取 Δθ，字典键: {list(obj.keys())}")
            delta_flat = None
    else:
        # 直接是张量（扁平化的）
        delta_flat = obj
    
    # 如果是扁平化的张量，需要恢复形状
    if delta_flat is not None:
        if model_path is None:
            raise ValueError("Δθ 是扁平化的张量，需要提供 --model 参数来恢复形状")
        
        print(f"检测到扁平化的 Δθ，正在恢复形状...")
        model = load_model_for_shapes(model_path, device="cpu")
        shapes, names = get_param_shapes_and_names(model)
        tensors = unflatten_to_shapes(delta_flat, shapes)
        delta_dict = {n: t for n, t in zip(names, tensors)}
        print(f"已恢复 Δθ 形状，共 {len(delta_dict)} 个参数")
    else:
        # 已经是字典格式，转换为 canonical 名称
        delta_dict_canonical = {}
        for name, tensor in delta_dict.items():
            cname = canonical_param_name(name)
            delta_dict_canonical[cname] = tensor.detach().cpu()
        delta_dict = delta_dict_canonical
    
    return delta_dict


def apply_unlearning(
    model_path: str,
    delta_theta_path: str,
    output_path: str,
    verify: bool = True
) -> Dict[str, torch.Tensor]:
    """
    执行遗忘操作：θ_unlearn = θ - Δθ
    
    Args:
        model_path: 原始模型路径
        delta_theta_path: Δθ 文件路径
        output_path: 输出路径（遗忘后的模型）
        verify: 是否验证参数形状一致性
    
    Returns:
        遗忘后的模型 state_dict
    """
    print("=" * 60)
    print("开始执行遗忘操作：θ_unlearn = θ - Δθ")
    print("=" * 60)
    
    # 1. 加载原始模型参数 θ
    print(f"\n1. 加载原始模型参数: {model_path}")
    original_state_dict = load_checkpoint_state_dict(model_path)
    original_params = collect_trainable_params(original_state_dict)
    print(f"   找到 {len(original_params)} 个可训练参数")
    
    # 2. 加载 Δθ
    print(f"\n2. 加载参数更新量 Δθ: {delta_theta_path}")
    delta_theta = load_delta_theta(delta_theta_path, model_path=model_path)
    print(f"   Δθ 包含 {len(delta_theta)} 个参数")
    
    # 3. 验证参数一致性
    if verify:
        print("\n3. 验证参数一致性...")
        missing_in_delta = []
        missing_in_original = []
        shape_mismatch = []
        
        for name in original_params.keys():
            if name not in delta_theta:
                missing_in_delta.append(name)
        
        for name in delta_theta.keys():
            if name not in original_params:
                missing_in_original.append(name)
            elif original_params[name].shape != delta_theta[name].shape:
                shape_mismatch.append((name, original_params[name].shape, delta_theta[name].shape))
        
        if missing_in_delta:
            print(f"   警告：Δθ 中缺少以下参数（将按 0 处理）:")
            for n in missing_in_delta[:5]:
                print(f"     - {n}")
            if len(missing_in_delta) > 5:
                print(f"     ... 共 {len(missing_in_delta)} 个")
        
        if missing_in_original:
            print(f"   警告：原始模型中缺少以下 Δθ 参数（将忽略）:")
            for n in missing_in_original[:5]:
                print(f"     - {n}")
            if len(missing_in_original) > 5:
                print(f"     ... 共 {len(missing_in_original)} 个")
        
        if shape_mismatch:
            print(f"   错误：以下参数形状不匹配:")
            for name, orig_shape, delta_shape in shape_mismatch[:5]:
                print(f"     - {name}: 原始 {orig_shape} vs Δθ {delta_shape}")
            if len(shape_mismatch) > 5:
                print(f"     ... 共 {len(shape_mismatch)} 个")
            raise ValueError("参数形状不匹配，无法执行遗忘操作")
        
        print("   ✓ 参数一致性验证通过")
    
    # 4. 计算 θ_unlearn = θ - Δθ
    print("\n4. 计算遗忘后的参数: θ_unlearn = θ - Δθ")
    unlearned_params = {}
    total_norm_original = 0.0
    total_norm_delta = 0.0
    total_norm_unlearned = 0.0
    
    for name, orig_tensor in original_params.items():
        delta_tensor = delta_theta.get(name, torch.zeros_like(orig_tensor))
        
        # 计算遗忘后的参数
        unlearned_tensor = orig_tensor - delta_tensor
        
        # 统计范数
        total_norm_original += orig_tensor.norm().item() ** 2
        total_norm_delta += delta_tensor.norm().item() ** 2
        total_norm_unlearned += unlearned_tensor.norm().item() ** 2
        
        unlearned_params[name] = unlearned_tensor
    
    total_norm_original = total_norm_original ** 0.5
    total_norm_delta = total_norm_delta ** 0.5
    total_norm_unlearned = total_norm_unlearned ** 0.5
    
    print(f"   原始参数总范数: {total_norm_original:.6f}")
    print(f"   Δθ 总范数: {total_norm_delta:.6f}")
    print(f"   遗忘后参数总范数: {total_norm_unlearned:.6f}")
    print(f"   相对变化: {(total_norm_unlearned / total_norm_original - 1) * 100:.2f}%")
    
    # 5. 恢复原始参数名格式并保存
    print(f"\n5. 保存遗忘后的模型: {output_path}")
    
    # 恢复原始参数名（可能包含 module. 等前缀）
    unlearned_state_dict = {}
    for orig_name, orig_tensor in original_state_dict.items():
        cname = canonical_param_name(orig_name)
        if cname in unlearned_params:
            unlearned_state_dict[orig_name] = unlearned_params[cname].to(orig_tensor.dtype)
        else:
            # 如果不是可训练参数，保持原值
            unlearned_state_dict[orig_name] = orig_tensor
    
    # 保存格式与原始 checkpoint 保持一致
    original_checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if isinstance(original_checkpoint, dict) and "state_dict" in original_checkpoint:
        output_checkpoint = {
            "state_dict": unlearned_state_dict,
            **{k: v for k, v in original_checkpoint.items() if k != "state_dict"}
        }
    else:
        output_checkpoint = unlearned_state_dict
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.isdir(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    torch.save(output_checkpoint, output_path)
    print(f"   ✓ 已保存到: {output_path}")
    
    print("\n" + "=" * 60)
    print("遗忘操作完成！")
    print("=" * 60)
    
    return unlearned_state_dict


def main():
    parser = argparse.ArgumentParser(
        description="执行遗忘操作：θ_unlearn = θ - Δθ",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用扁平化的 Δθ（需要模型来恢复形状）
  python apply_unlearning.py \\
      --model model.pt \\
      --delta-theta hvp_results/delta_theta.pt \\
      --output unlearned_model.pt

  # 使用已恢复形状的 Δθ
  python apply_unlearning.py \\
      --model model.pt \\
      --delta-theta hvp_results/delta_theta_shaped.pt \\
      --output unlearned_model.pt \\
      --no-verify
        """
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        required=True,
        help="原始模型 checkpoint 路径（model.pt）"
    )
    
    parser.add_argument(
        "--delta-theta", "-d",
        type=str,
        required=True,
        help="参数更新量 Δθ 文件路径（.pt 格式，可以是扁平化的张量或已恢复形状的字典）"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="输出路径（遗忘后的模型 checkpoint）"
    )
    
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="跳过参数形状一致性验证"
    )
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    if not os.path.exists(args.model):
        print(f"错误：模型文件不存在: {args.model}")
        sys.exit(1)
    
    if not os.path.exists(args.delta_theta):
        print(f"错误：Δθ 文件不存在: {args.delta_theta}")
        sys.exit(1)
    
    try:
        apply_unlearning(
            model_path=args.model,
            delta_theta_path=args.delta_theta,
            output_path=args.output,
            verify=not args.no_verify
        )
    except Exception as e:
        print(f"\n错误：执行遗忘操作时出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
