import os
import re
import torch
import argparse
import torch.nn as nn
from cords.utils.models.resnet import ResNet18

HVP_RESULTS_DIR = r"c:\Users\14159\Desktop\初步代码结果\cords\gradmatch_results\hvp_results"
HVP_CACHE_DIR = r"c:\Users\14159\Desktop\初步代码结果\cords\gradmatch_results\hvp_cache"
MODEL_DIR = r"c:\Users\14159\Desktop\初步代码结果\cords\results\SL\cifar10\GradMatchPB\ResNet18\0.1\1\1"


def _safe_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _extract_tensor(obj, prefer_keys=("delta_theta", "alpha", "tensor", "data")):
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        for k in prefer_keys:
            if k in obj and isinstance(obj[k], torch.Tensor):
                return obj[k]
        for v in obj.values():
            if isinstance(v, torch.Tensor):
                return v
    raise ValueError(f"无法从文件对象中提取张量：{type(obj)}")


def _list_G_chunks(dir_path: str):
    if not os.path.isdir(dir_path):
        raise FileNotFoundError(f"未找到目录：{dir_path}")
    files = [f for f in os.listdir(dir_path) if re.match(r"^G_chunk_\d+\.pt$", f)]
    if not files:
        raise FileNotFoundError("未找到任何 G_chunk_*.pt 文件")
    files.sort(key=lambda name: int(re.search(r"(\d+)", name).group(1)))
    return [os.path.join(dir_path, f) for f in files]


def _load_alpha(alpha_path: str) -> torch.Tensor:
    if not os.path.exists(alpha_path):
        raise FileNotFoundError(f"未找到 alpha 文件：{alpha_path}")
    obj = _safe_load(alpha_path)
    alpha = _extract_tensor(obj, prefer_keys=("alpha", "tensor", "data"))
    if alpha.dim() == 2 and alpha.shape[1] == 1:
        alpha = alpha.view(-1)
    elif alpha.dim() != 1:
        alpha = alpha.flatten()
    return alpha.to(dtype=torch.float32, device="cpu")


def _reconstruct_delta_theta(alpha: torch.Tensor, chunk_paths):
    k = alpha.numel()
    parts = []
    for p in chunk_paths:
        obj = _safe_load(p)
        G_i = _extract_tensor(obj, prefer_keys=("tensor", "data"))
        if G_i.dim() != 2:
            G_i = G_i.reshape(-1, k)
        if G_i.shape[1] != k:
            raise ValueError(f"块列数与 alpha 长度不匹配：{p}, {G_i.shape[1]} != {k}")
        G_i = G_i.to(dtype=torch.float32, device="cpu")
        parts.append(G_i.matmul(alpha))
    return torch.cat(parts, dim=0)


def read_delta_theta(save_if_missing: bool = True) -> torch.Tensor:
    delta_path = os.path.join(HVP_RESULTS_DIR, "delta_theta.pt")
    if os.path.exists(delta_path):
        obj = _safe_load(delta_path)
        delta_theta = _extract_tensor(obj, prefer_keys=("delta_theta", "tensor", "data"))
        return delta_theta.to(dtype=torch.float32, device="cpu")

    alpha_path = os.path.join(HVP_RESULTS_DIR, "alpha.pt")
    alpha = _load_alpha(alpha_path)
    chunk_paths = _list_G_chunks(HVP_CACHE_DIR)
    delta_theta = _reconstruct_delta_theta(alpha, chunk_paths)

    if save_if_missing:
        os.makedirs(HVP_RESULTS_DIR, exist_ok=True)
        torch.save(delta_theta, delta_path)

    return delta_theta


def load_model_for_shapes(model_path: str, device: str = "cpu") -> nn.Module:
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = ResNet18(num_classes=10)
    # 适配 CIFAR-10 的输入尺寸
    model.conv1 = nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
    model.maxpool = nn.Identity()
    # 加载权重（支持直接 state_dict 或 checkpoint 包含 state_dict）
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model

def get_param_shapes_and_names(model: nn.Module):
    shapes = []
    names = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            shapes.append(p.shape)
            names.append(name)
    return shapes, names

def unflatten_to_shapes(flat: torch.Tensor, shapes):
    flat = flat.view(-1)
    parts = []
    idx = 0
    total = flat.numel()
    for s in shapes:
        # 计算该参数的元素总数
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

def find_latest_model_checkpoint(base_dir: str):
    # 自动在 results/, results0/, results1/ 下递归查找最新的 model.pt
    candidates = []
    search_roots = [
        os.path.join(base_dir, "results"),
        os.path.join(base_dir, "results0"),
        os.path.join(base_dir, "results1"),
    ]
    for root in search_roots:
        if os.path.isdir(root):
            for path in glob.glob(os.path.join(root, "**", "model.pt"), recursive=True):
                try:
                    mtime = os.path.getmtime(path)
                except Exception:
                    mtime = 0
                candidates.append((mtime, path))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]

def restore_delta_theta_original_shape(model_path: str, save: bool = True):
    # 1) 读取或重建扁平 Δθ
    delta = read_delta_theta(save_if_missing=True).to("cpu")
    # 2) 加载模型，获取参数顺序与形状
    model = load_model_for_shapes(model_path, device="cpu")
    shapes, names = get_param_shapes_and_names(model)
    # 3) 依序切分并恢复形状
    tensors = unflatten_to_shapes(delta, shapes)
    shaped = {n: t for n, t in zip(names, tensors)}
    # 4) 保存结果（便于下次直接读取）
    if save:
        out_dir = HVP_RESULTS_DIR
        os.makedirs(out_dir, exist_ok=True)
        torch.save(shaped, os.path.join(out_dir, "delta_theta_shaped.pt"))
    return shaped

def print_original_and_delta_params(model_path: str, print_full: bool = False, sample_k: int = 10):
    """
    打印原始参数值（从 model.pt 加载）以及现在算出来的参数（Δθ，已恢复成形状）。
    默认仅打印每个参数前 sample_k 个元素；加 --print-full 可打印完整张量。
    """
    model = load_model_for_shapes(model_path)
    shaped_path = os.path.join(HVP_RESULTS_DIR, "delta_theta_shaped.pt")
    if not os.path.isfile(shaped_path):
        raise FileNotFoundError(f"未找到 {shaped_path}，请先恢复 Δθ 形状。")

    delta_shaped = torch.load(shaped_path, map_location="cpu")

    with torch.no_grad():
        for name, param in model.named_parameters():
            print(f"参数: {name} | 形状: {tuple(param.shape)}")
            # 原始参数
            p = param.detach().cpu()
            if print_full:
                print(f"原始参数值:\n{p}")
                print(f"原始参数范数: {float(p.norm()):.6g}")
            else:
                pflat = p.flatten()
                print(f"原始参数前{sample_k}个值: {pflat[:sample_k].tolist()} | 范数: {float(pflat.norm()):.6g}")

            # Δθ（现在算出来的参数）
            if name in delta_shaped:
                dt = delta_shaped[name].detach().cpu()
                if print_full:
                    print(f"Δθ 值:\n{dt}")
                    print(f"Δθ 范数: {float(dt.norm()):.6g}")
                else:
                    dflat = dt.flatten()
                    print(f"Δθ 前{sample_k}个值: {dflat[:sample_k].tolist()} | 范数: {float(dflat.norm()):.6g}")

                    # 参考：更新后参数的前几个值（原始 + Δθ），便于直观对比
                    updated = p.flatten()[:sample_k] + dflat[:sample_k]
                    print(f"更新后参数前{sample_k}个值(原始+Δθ): {updated.tolist()}")
            else:
                print(f"Δθ 缺失该参数: {name}")

            print("-" * 80)

# 默认模型文件路径（已按你的要求设置）
DEFAULT_MODEL_PATH = r"C:\Users\14159\Desktop\初步代码结果\cords\results\SL\cifar10\GradMatchPB\ResNet18\0.1\1\1\model.pt"
def resolve_model_path(model_arg: str) -> str:
    # 允许传入目录或完整文件路径
    path = model_arg
    if os.path.isdir(path):
        candidate = os.path.join(path, "model.pt")
        if os.path.exists(candidate):
            return candidate
        raise FileNotFoundError(f"指定目录未找到 model.pt: {candidate}")
    if os.path.isfile(path):
        return path
    raise FileNotFoundError(f"指定的模型路径不存在: {path}")

# 在文件中新增一个验证函数
def verify_delta_theta_shapes(model_path: str) -> bool:
    import os
    import torch
    model = load_model_for_shapes(model_path)
    param_shapes, param_names = get_param_shapes_and_names(model)
    shaped_path = os.path.join(HVP_RESULTS_DIR, "delta_theta_shaped.pt")
    shaped = torch.load(shaped_path, map_location="cpu")
    if len(shaped) != len(param_names):
        print(f"参数数量不一致: shaped={len(shaped)}, model={len(param_names)}")
        return False
    for name, shape in zip(param_names, param_shapes):
        if name not in shaped:
            print(f"缺失参数: {name}")
            return False
        if tuple(shaped[name].shape) != tuple(shape):
            print(f"形状不一致: {name}: shaped={tuple(shaped[name].shape)}, model={tuple(shape)}")
            return False
    print("Δθ 形状与原始模型参数形状完全一致")
    return True

if __name__ == "__main__":
    delta = read_delta_theta(save_if_missing=True)
    print(f"Δθ 形状: {tuple(delta.shape)}")
    print(f"Δθ 范数: {float(torch.norm(delta)):.6f}")
    parser = argparse.ArgumentParser(description="恢复 Δθ 的原始形状并打印参数")
    parser.add_argument("--model", type=str, required=False, default=DEFAULT_MODEL_PATH, help="模型checkpoint路径（model.pt）")
    parser.add_argument("--print-full", action="store_true", help="是否打印完整参数张量；默认打印前10个元素")
    parser.add_argument("--sample-k", type=int, default=10, help="每个参数打印的元素个数")
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"提示：忽略未知参数 {unknown}")
    model_path = args.model or DEFAULT_MODEL_PATH
    if not os.path.isfile(model_path):
        raise SystemExit(f"模型文件不存在：{model_path}")

    shaped = restore_delta_theta_original_shape(model_path, save=True)
    print(f"已恢复 Δθ 形状，共 {len(shaped)} 个参数")
    for k in list(shaped.keys())[:5]:
        print(f"{k}: {tuple(shaped[k].shape)}")

    # 新增：打印原始参数值和 Δθ 值
    print_original_and_delta_params(model_path, print_full=args.print_full, sample_k=args.sample_k)
    ok = verify_delta_theta_shapes(model_path)
    print("验证结果：一致" if ok else "验证结果：不一致")
