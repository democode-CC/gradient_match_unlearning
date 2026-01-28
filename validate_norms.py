import os
import argparse
import torch
import numpy as np
import re

# 为避免模型依赖（如 torchvision），此脚本内置最小化的 Δθ 重建逻辑，并优先使用逐元素 r 的形状与顺序。

# 默认目录结构基于 GradMatch 输出：<gradmatch_dir>/{hvp_results,hvp_cache}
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


# 与 sum_model_params.py 保持一致的默认 r 输出位置（用于兜底）
DEFAULT_R_PT_PATH = None  # 在 main 中基于 --gradmatch-dir 解析


def _extract_state_dict(obj):
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        return obj["state_dict"]
    if isinstance(obj, dict):
        # 有可能直接是 state_dict
        return obj
    raise ValueError(f"r 文件格式不符合预期：{type(obj)}")


def canonical_param_name(name: str) -> str:
    for prefix in ("module.", "model.", "net."):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def load_r_shaped(gradmatch_dir: str, model_names: list):
    """
    尝试读取逐元素 r（state_dict 形状），并对齐到模型参数名。
    优先从 gradmatch_dir/param_sum_minus_grad_sum.pt，备选 DEFAULT_R_PT_PATH。
    返回：{name: tensor}
    """
    candidates = [
        os.path.join(gradmatch_dir, "param_sum_minus_grad_sum.pt"),
        DEFAULT_R_PT_PATH,
    ]
    r_path = next((p for p in candidates if os.path.isfile(p)), None)
    if not r_path:
        return None, None
    obj = _safe_load(r_path)
    sd = _extract_state_dict(obj)
    # 构造原始->canonical 映射
    canon_map = {canonical_param_name(k): k for k in sd.keys()}
    aligned = {}
    missing = []
    for name in model_names:
        key = canon_map.get(canonical_param_name(name))
        if key is None:
            missing.append(name)
            continue
        t = sd[key]
        if not torch.is_tensor(t):
            t = torch.as_tensor(t)
        aligned[name] = t.detach().cpu().to(dtype=torch.float32)
    return aligned, {"path": r_path, "missing": missing}


def load_r_flat_then_unflatten(gradmatch_dir: str, shapes: list, names: list):
    """
    兜底：从 hvp_cache/r.pt 读取展平向量并按模型形状切分。
    注意：若写入 r 向量时使用的展平顺序与模型不一致，可能导致错位；此处仅作为备选。
    """
    r_flat_path = os.path.join(gradmatch_dir, "hvp_cache", "r.pt")
    if not os.path.isfile(r_flat_path):
        return None, None
    r_flat = _safe_load(r_flat_path)
    if isinstance(r_flat, dict):
        # 兼容保存为 {tensor: ...}
        for v in r_flat.values():
            if isinstance(v, torch.Tensor):
                r_flat = v
                break
    if not isinstance(r_flat, torch.Tensor):
        r_flat = torch.as_tensor(r_flat)
    r_flat = r_flat.view(-1).detach().cpu().to(dtype=torch.float32)
    total = int(np.prod([np.prod(s) for s in shapes]))
    if r_flat.numel() < total:
        return None, None
    # 将展平向量切分为一维向量（无需原始多维形状，仅用于范数统计）
    parts = []
    idx = 0
    for s in shapes:
        n = int(np.prod(s))
        parts.append(r_flat[idx:idx+n])
        idx += n
    aligned = {n: t for n, t in zip(names, parts)}
    return aligned, {"path": r_flat_path, "missing": []}


def compute_norms_per_layer(tensors_by_name: dict, names: list):
    norms = []
    for n in names:
        t = tensors_by_name.get(n)
        if t is None:
            norms.append(np.nan)
        else:
            norms.append(float(t.detach().cpu().view(-1).norm()))
    arr = np.array(norms, dtype=np.float64)
    stats = {
        "count": int(np.isfinite(arr).sum()),
        "min": float(np.nanmin(arr)) if np.isfinite(arr).any() else np.nan,
        "max": float(np.nanmax(arr)) if np.isfinite(arr).any() else np.nan,
        "mean": float(np.nanmean(arr)) if np.isfinite(arr).any() else np.nan,
        "median": float(np.nanmedian(arr)) if np.isfinite(arr).any() else np.nan,
    }
    return arr, stats


def main():
    parser = argparse.ArgumentParser(description="打印各层 r 与 Δθ 的范数分布（轻量验证）")
    parser.add_argument("--model", type=str, default=None, help="模型 checkpoint 路径（model.pt），若缺省则使用 r 的形状")
    parser.add_argument("--gradmatch-dir", type=str, default=None, help="GradMatch 结果目录（包含 hvp_cache/ 与 param_sum_minus_grad_sum.pt）")
    parser.add_argument("--top", type=int, default=12, help="按 Δθ 范数显示前 N 层")
    parser.add_argument("--limit", type=int, default=0, help="只统计前 L 层（0 表示全部）")
    args = parser.parse_args()

    # 0) 解析目录结构
    gradmatch_dir = args.gradmatch_dir or os.path.join(os.path.dirname(__file__), "gradmatch_results")
    print(f"[调试] gradmatch_dir={gradmatch_dir}")
    hvp_results_dir = os.path.join(gradmatch_dir, "hvp_results")
    hvp_cache_dir = os.path.join(gradmatch_dir, "hvp_cache")
    global DEFAULT_R_PT_PATH
    DEFAULT_R_PT_PATH = os.path.join(gradmatch_dir, "param_sum_minus_grad_sum.pt")

    # 1) 获取参数顺序与形状：优先从逐元素 r 的 state_dict（避免模型/torchvision 依赖）
    model_path = args.model
    shapes, names = None, None
    shaped_r_path = os.path.join(gradmatch_dir, "param_sum_minus_grad_sum.pt")
    if os.path.isfile(shaped_r_path):
        obj = _safe_load(shaped_r_path)
        sd = _extract_state_dict(obj)
        # 直接使用 state_dict 的插入顺序作为参数顺序（与保存模型的顺序一致）
        names = list(sd.keys())
        # 归一化名称以去除可能的前缀
        names = [canonical_param_name(n) for n in names]
        shapes = [tuple(v.shape) if torch.is_tensor(v) else tuple(np.array(v).shape) for v in sd.values()]
        print(f"[调试] 使用逐元素r推断 shapes，参数数={len(names)}")
    elif model_path is not None and os.path.isfile(model_path):
        # 若未提供逐元素 r，则尝试通过模型（可能需要 torchvision，建议尽量提供 r 文件）
        from read_delta_theta import load_model_for_shapes, get_param_shapes_and_names
        model = load_model_for_shapes(model_path, device="cpu")
        shapes, names = get_param_shapes_and_names(model)
        print(f"[调试] 使用模型推断 shapes，参数数={len(names)}")
    else:
        # 尝试通过梯度文件推断维度（仅一维分段，用于范数统计）
        grad_files = [f for f in os.listdir(gradmatch_dir) if f.startswith("param_grads_epoch_unknown__") and f.endswith(".npy")]
        if not grad_files:
            raise SystemExit("无法确定参数形状：请提供 param_sum_minus_grad_sum.pt 或 --model 路径，或确保有梯度文件。")
        grad_files.sort()
        names = [f.replace("param_grads_epoch_unknown__", "").replace(".npy", "").replace("__", ".") for f in grad_files]
        shapes = []
        for gf in grad_files:
            arr = np.load(os.path.join(gradmatch_dir, gf), mmap_mode='r')
            # 形状 (k, n)，我们仅记录 n
            if arr.ndim != 2:
                n = int(arr.size)
            else:
                n = int(arr.shape[1])
            shapes.append((n,))
        print(f"[调试] 使用梯度文件推断 shapes，参数数={len(names)}")
    if args.limit > 0:
        shapes = shapes[:args.limit]
        names = names[:args.limit]

    # 2) 读取或重建 Δθ，并按照 shapes 切分（若失败则仅统计 r）
    delta_by_name = None
    print("[调试] 开始 Δθ 重建流程", flush=True)
    try:
        alpha_path = os.path.join(hvp_results_dir, "alpha.pt")
        print(f"[调试] 尝试读取 alpha: {alpha_path}", flush=True)
        alpha = _load_alpha(alpha_path)
        print(f"[调试] alpha 加载成功，长度={alpha.numel()}", flush=True)
        chunk_paths = _list_G_chunks(hvp_cache_dir)
        print(f"[调试] 发现 {len(chunk_paths)} 个 G_chunk 文件", flush=True)
        delta_flat = _reconstruct_delta_theta(alpha, chunk_paths).to("cpu")
        # 按 shapes 切分成一维向量
        delta_parts = []
        idx = 0
        for s in shapes:
            n = int(np.prod(s))
            delta_parts.append(delta_flat[idx:idx+n])
            idx += n
        delta_by_name = {n: t for n, t in zip(names, delta_parts)}
        print(f"[调试] Δθ 重建成功，总长度={delta_flat.numel()}，分段数={len(delta_parts)}")
    except Exception as e:
        print(f"[提示] Δθ 读取/重建失败：{e}\n将仅打印 r 的分布。若需 Δθ，请先运行 HVP 分解生成 alpha 与 G 分块。", flush=True)
    print("[调试] Δθ 步骤完成（可能失败但不中断）", flush=True)

    # 3) 加载 r（优先 shaped 文件，失败则尝试 flat 文件）
    r_by_name, r_meta = load_r_shaped(gradmatch_dir, names)
    r_source = None
    if r_by_name is None:
        print("[调试] 逐元素 r 不可用，尝试 hvp_cache/r.pt", flush=True)
        r_by_name, r_meta = load_r_flat_then_unflatten(gradmatch_dir, shapes, names)
        r_source = "hvp_cache/r.pt"
    else:
        r_source = "param_sum_minus_grad_sum.pt"

    if r_by_name is None:
        print("未找到 r 文件；请先运行 sum_model_params.py 生成 r。")
        return
    print(f"[调试] r 加载成功，来源={r_source}，缺失数={len(r_meta.get('missing', []))}", flush=True)

    # 4) 计算分布与打印
    r_norms, r_stats = compute_norms_per_layer(r_by_name, names)
    d_norms, d_stats = (None, None)
    if delta_by_name is not None:
        d_norms, d_stats = compute_norms_per_layer(delta_by_name, names)

    # 排序并打印 topN（优先按 Δθ 范数；若 Δθ 不可用，则按 r 范数）
    if d_norms is not None:
        order = np.argsort(-d_norms)  # 按 Δθ 降序
    else:
        order = np.argsort(-r_norms)  # 仅 r 可用时按 r 降序
    topN = args.top if args.top > 0 else len(order)
    print(f"来源: r={r_source}, 路径={r_meta['path']}")
    if r_meta.get("missing"):
        print(f"提示：r 缺失 {len(r_meta['missing'])} 层，已用 NaN 计入统计。示例缺失: {r_meta['missing'][:3]}")
    print("\n== 全局统计 ==")
    print(f"r  : count={r_stats['count']} mean={r_stats['mean']:.6g} median={r_stats['median']:.6g} min={r_stats['min']:.6g} max={r_stats['max']:.6g}")
    if d_stats is not None:
        print(f"Δθ : count={d_stats['count']} mean={d_stats['mean']:.6g} median={d_stats['median']:.6g} min={d_stats['min']:.6g} max={d_stats['max']:.6g}")

    if d_norms is not None:
        print("\n== 按 Δθ 范数 TopN 层 ==")
        header = f"{'rank':>4}  {'layer':<50}  {'r_norm':>12}  {'Δθ_norm':>12}  {'ratio(Δθ/r)':>12}"
        print(header)
        print("-" * len(header))
        for i in range(min(topN, len(order))):
            idx = int(order[i])
            name = names[idx]
            rn = r_norms[idx]
            dn = d_norms[idx]
            ratio = float(dn / rn) if np.isfinite(rn) and rn > 0 else np.nan
            print(f"{i+1:>4}  {name:<50}  {rn:>12.6g}  {dn:>12.6g}  {ratio:>12.6g}")
    else:
        print("\n== 按 r 范数 TopN 层 ==")
        header = f"{'rank':>4}  {'layer':<50}  {'r_norm':>12}"
        print(header)
        print("-" * len(header))
        for i in range(min(topN, len(order))):
            idx = int(order[i])
            name = names[idx]
            rn = r_norms[idx]
            print(f"{i+1:>4}  {name:<50}  {rn:>12.6g}")

    # 额外：输出几个极小层，便于观察断层现象
    if d_norms is not None:
        print("\n== 按 Δθ 范数最小的几层 ==")
        tail_order = np.argsort(d_norms)  # 升序
        for i in range(min(6, len(tail_order))):
            idx = int(tail_order[i])
            name = names[idx]
            rn = r_norms[idx]
            dn = d_norms[idx]
            ratio = float(dn / rn) if np.isfinite(rn) and rn > 0 else np.nan
            print(f"{i+1:>4}  {name:<50}  {rn:>12.6g}  {dn:>12.6g}  {ratio:>12.6g}")


if __name__ == "__main__":
    main()
