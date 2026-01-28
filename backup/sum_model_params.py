import torch
from typing import Union, Dict
import numpy as np
import os


# 默认检查点路径（未传入 --checkpoint 时使用）
DEFAULT_CHECKPOINT_PATH = r"C:\Users\14159\Desktop\初步代码结果\cords\results\SL\cifar10\GradMatchPB\ResNet18\0.1\1\1\model.pt"

# 默认 GradMatch 结果目录（含 param_grads_*.npy）
DEFAULT_GRADMATCH_RESULTS_DIR = r"C:\Users\14159\Desktop\初步代码结果\cords\gradmatch_results"

# 新增：默认输出 .pt 的备用路径
DEFAULT_OUT_PT_PATH = r"C:\Users\14159\Desktop\初步代码结果\cords\gradmatch_results\param_sum_minus_grad_sum.pt"

# 新增：在候选路径中选择首个存在的路径
def pick_first_existing(candidates, is_dir: bool):
    for p in candidates:
        if not p:
            continue
        try:
            if is_dir and os.path.isdir(p):
                return p
            if not is_dir and os.path.isfile(p):
                return p
        except Exception:
            pass
    return None


# 解析文件名为可读的参数名（去掉前缀与 epoch 标签，按“.”层级输出）
def parse_param_name_from_fname(fname: str) -> str:
    prefix = "param_grads_"
    if not fname.startswith(prefix) or not fname.endswith(".npy"):
        return fname
    core = fname[len(prefix):-4]  # 去掉前缀与 .npy
    parts = core.split("__")
    # 假设文件名格式：param_grads_{epoch}__{param.parts...}
    param_parts = parts[1:] if len(parts) >= 2 else parts
    return ".".join(param_parts)


# 统一 state_dict 参数名，去掉常见前缀
def canonical_param_name(name: str) -> str:
    for prefix in ("module.", "model.", "net."):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def _load_checkpoint_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    """
    加载 checkpoint 并返回 state_dict（兼容 {'state_dict': ...} 与直接 state_dict）。
    """
    # 兼容 weights_only=False 的旧存档
    try:
        obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(checkpoint_path, map_location="cpu")
    state_dict = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
    return state_dict

def _collect_trainable_params(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    仅收集浮点类型的 weight/bias 参数，并做 canonical 命名。
    返回：{canonical_name: tensor(cpu)}。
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


# 逐参数梯度求和（如有同名参数在不同 epoch 的文件，则累加；跳过非有限值）
def sum_gradmatch_gradients_per_param_elementwise(grad_dir: str, needed_params: Dict[str, torch.Tensor], mmap: bool = True) -> Dict[str, torch.Tensor]:
    """
    对每个参数逐元素地在 k 维上求和，返回与参数形状一致的张量：
    - 输入 needed_params: {canonical_name: tensor}（仅用于形状和 dtype 参考）
    - 每个文件形状约为 (k, param_shape...)，在 axis=0 上求和得到 (param_shape...)。
    - 若文件缺失或包含非有限值，非有限值以 0 替换，缺失则用 0 张量。
    """
    if not os.path.isdir(grad_dir):
        raise FileNotFoundError(f"梯度目录不存在: {grad_dir}")

    results: Dict[str, torch.Tensor] = {}
    for cname, ref_tensor in needed_params.items():
        file_name = cname.replace('.', '__') + '.npy'
        path = os.path.join(grad_dir, f"param_grads_epoch_unknown__{file_name}")
        if not os.path.exists(path):
            results[cname] = torch.zeros_like(ref_tensor, device='cpu')
            continue

        arr = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
        # 统计并替换非有限值
        finite_mask = np.isfinite(arr)
        if not np.all(finite_mask):
            n_nan = int(np.isnan(arr).sum())
            n_posinf = int(np.isposinf(arr).sum())
            n_neginf = int(np.isneginf(arr).sum())
            print(f"[警告] 非有限值存在于 {file_name} -> NaN={n_nan}, +Inf={n_posinf}, -Inf={n_neginf}")
        arr = np.where(finite_mask, arr, 0.0)

        # 兼容不同维度：确保第一维是 k，然后在 axis=0 求和
        if arr.ndim == 0:
            # 单值（极不可能），按形状广播
            summed = np.zeros(ref_tensor.shape, dtype=np.float64)
        elif arr.ndim == 1:
            # 只有 k 维，参数可能为标量
            if ref_tensor.numel() == 1:
                summed = np.sum(arr, dtype=np.float64)
                summed = np.array(summed, dtype=np.float64).reshape(ref_tensor.shape)
            else:
                # 文件结构异常，回退为全 0
                print(f"[警告] {file_name} 形状为 {arr.shape}，与参数元素数不符，按 0 处理。")
                summed = np.zeros(ref_tensor.shape, dtype=np.float64)
        else:
            # 标准情况：(k, ...param_shape...)
            # 为避免溢出，使用 float64 在 k 维累加
            summed = np.sum(arr, axis=0, dtype=np.float64)
            # 若形状不完全一致，则安全 reshape/截断
            try:
                summed = summed.reshape(ref_tensor.shape)
            except Exception:
                flat = summed.reshape(-1)
                target = ref_tensor.numel()
                if flat.size < target:
                    flat = np.pad(flat, (0, target - flat.size), mode='constant')
                else:
                    flat = flat[:target]
                summed = flat.reshape(ref_tensor.shape)

        results[cname] = torch.from_numpy(summed).to(dtype=ref_tensor.dtype)
    return results


def _save_diffs_as_pt(out_path: str, diffs: dict, checkpoint_path: str) -> None:
    """
    将按参数的差值（逐元素：参数值 - 梯度和）保存为 .pt 文件，保持与原始 checkpoint 的存储方式一致：
    - 若原始为 {'state_dict': ...}，则保存为 {'state_dict': out_state_dict}
    - 若原始为 state_dict，直接保存为 out_state_dict

    参数名与原始保持一致（恢复可能存在的 'module.' 等前缀），dtype 与原始参数一致。
    支持 diffs 的值为标量或张量；若为张量则保持形状。
    """
    try:
        obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(checkpoint_path, map_location="cpu")
    has_state_dict = isinstance(obj, dict) and "state_dict" in obj
    state_dict = obj["state_dict"] if has_state_dict else obj

    canon_to_orig = {}
    dtypes = {}
    shapes = {}
    for orig_name, t in state_dict.items():
        cname = canonical_param_name(orig_name)
        canon_to_orig[cname] = orig_name
        if torch.is_tensor(t) and t.dtype.is_floating_point:
            dtypes[cname] = t.dtype
            shapes[cname] = tuple(t.shape)
        else:
            dtypes[cname] = torch.float32
            shapes[cname] = ()

    out_state_dict = {}
    for cname, diff in diffs.items():
        orig_name = canon_to_orig.get(cname, cname)
        dtype = dtypes.get(cname, torch.float32)
        if torch.is_tensor(diff):
            out_state_dict[orig_name] = diff.detach().cpu().to(dtype)
        else:
            # 标量兼容
            shape = shapes.get(cname, ())
            if len(shape) == 0:
                out_state_dict[orig_name] = torch.tensor(diff, dtype=dtype)
            else:
                # 若给了标量但需要形状，则广播为该形状
                out_state_dict[orig_name] = torch.full(shape, float(diff), dtype=dtype)

    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    save_obj = {"state_dict": out_state_dict} if has_state_dict else out_state_dict
    torch.save(save_obj, out_path)

if __name__ == "__main__":
    import argparse
    import sys
    import os
    parser = argparse.ArgumentParser(description="逐元素计算 r = 参数值 - GradMatch梯度和，并保存为与原始形状一致的 state_dict")
    parser.add_argument("--checkpoint", "-c", required=False, help="模型检查点路径（如 ...\\model.pt）")
    parser.add_argument("--grad-dir", "-g", required=False, help="GradMatch梯度目录（含 param_grads_*.npy）")
    parser.add_argument("--out-pt", required=False, help="输出的 .pt 文件路径（默认 gradmatch_results/param_sum_minus_grad_sum.pt）")
    parser.add_argument("--abs", action="store_true", help="保留兼容参数，无效：逐元素模式不会按绝对值求和")
    args = parser.parse_args()

    if args.abs:
        print("[提示] 逐元素模式下 --abs 不适用，已忽略。")

    grad_dir = pick_first_existing(
        [
            args.grad_dir,
            DEFAULT_GRADMATCH_RESULTS_DIR,
            os.path.join(os.getcwd(), "gradmatch_results"),
        ],
        is_dir=True,
    )
    if not grad_dir:
        print("未找到可用的梯度目录（尝试了传入目录与默认目录）")
        sys.exit(1)

    checkpoint_path = pick_first_existing(
        [
            args.checkpoint,
            DEFAULT_CHECKPOINT_PATH,
        ],
        is_dir=False,
    )
    if not checkpoint_path:
        print("未找到可用的检查点文件（尝试了传入路径与默认路径）")
        sys.exit(1)

    state_dict = _load_checkpoint_state_dict(checkpoint_path)
    trainable = _collect_trainable_params(state_dict)
    grad_sums = sum_gradmatch_gradients_per_param_elementwise(grad_dir, trainable, mmap=True)

    # r = 参数值 - 逐元素梯度和（按形状）
    diffs = {}
    missing_grads = []
    for cname, param_tensor in trainable.items():
        gsum = grad_sums.get(cname)
        if gsum is None:
            missing_grads.append(cname)
            gsum = torch.zeros_like(param_tensor)
        diffs[cname] = (param_tensor - gsum).to(param_tensor.dtype)

    if missing_grads:
        print("以下参数缺少梯度文件，已按 0 处理：")
        for n in missing_grads[:10]:
            print(f"- {n}")
        if len(missing_grads) > 10:
            print("...")

    # 输出路径解析
    out_path = args.out_pt or os.path.join(grad_dir, "param_sum_minus_grad_sum.pt")
    if not os.path.isdir(os.path.dirname(out_path)):
        out_path = DEFAULT_OUT_PT_PATH

    _save_diffs_as_pt(out_path, diffs, checkpoint_path)
    print(f"r（逐元素）已保存到: {out_path}")

    # 同步写入 hvp_cache/r.pt 以便分块 HVP 复用
    hvp_cache_dir = os.path.join(grad_dir, "hvp_cache")
    try:
        os.makedirs(hvp_cache_dir, exist_ok=True)
        r_cache_path = os.path.join(hvp_cache_dir, "r.pt")
        # 直接保存展平后的向量形式，便于快速加载
        flat_r = torch.cat([t.reshape(-1) for t in diffs.values()]).detach().cpu().float()
        torch.save(flat_r, r_cache_path)
        print(f"r 向量已同步保存到: {r_cache_path}")
    except Exception as e:
        print(f"[警告] 写入 hvp_cache/r.pt 失败: {e}")
