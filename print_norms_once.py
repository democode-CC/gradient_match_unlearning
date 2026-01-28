import os
import re
import sys
import torch
import numpy as np

def safe_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")

def extract_tensor(obj, prefer_keys=("delta_theta", "alpha", "tensor", "data")):
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        for k in prefer_keys:
            if k in obj and isinstance(obj[k], torch.Tensor):
                return obj[k]
        for v in obj.values():
            if isinstance(v, torch.Tensor):
                return v
    raise ValueError(f"无法从对象中提取张量: {type(obj)}")

def list_G_chunks(dir_path: str):
    files = [f for f in os.listdir(dir_path) if re.match(r"^G_chunk_\d+\.pt$", f)]
    files.sort(key=lambda name: int(re.search(r"(\d+)", name).group(1)))
    return [os.path.join(dir_path, f) for f in files]

def canonical(name: str) -> str:
    for p in ("module.", "model.", "net."):
        if name.startswith(p):
            return name[len(p):]
    return name

def main():
    gradmatch_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "gradmatch_results")
    hvp_results_dir = os.path.join(gradmatch_dir, "hvp_results")
    hvp_cache_dir = os.path.join(gradmatch_dir, "hvp_cache")

    print(f"gradmatch_dir={gradmatch_dir}")

    # r shaped
    r_path = os.path.join(gradmatch_dir, "param_sum_minus_grad_sum.pt")
    if not os.path.isfile(r_path):
        print("缺少 param_sum_minus_grad_sum.pt，无法继续")
        return
    obj = safe_load(r_path)
    sd = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
    try:
        keys = list(sd.keys())
        print(f"r state_dict keys={len(keys)}")
    except Exception as e:
        print(f"无法枚举 r state_dict 键: {e}")
        return
    names = [canonical(n) for n in sd.keys()]
    r_tensors = []
    for n, v in zip(names, sd.values()):
        try:
            t = v.detach().cpu().float() if torch.is_tensor(v) else torch.as_tensor(v, dtype=torch.float32)
        except Exception as e:
            print(f"转换 r[{n}] 失败: {e}")
            return
        r_tensors.append((n, t))
    r_norms = np.array([ float(t.view(-1).norm()) for _, t in r_tensors ], dtype=np.float64)

    # delta
    d_norms = None
    try:
        alpha = extract_tensor(safe_load(os.path.join(hvp_results_dir, "alpha.pt")), prefer_keys=("alpha","tensor","data")).view(-1).float().cpu()
        chunk_paths = list_G_chunks(hvp_cache_dir)
        parts = []
        for p in chunk_paths:
            G_i = extract_tensor(safe_load(p), prefer_keys=("tensor","data"))
            if G_i.dim() != 2:
                G_i = G_i.reshape(-1, alpha.numel())
            parts.append(G_i.float().cpu().matmul(alpha))
        delta_flat = torch.cat(parts, dim=0)
        # 切分为同样的参数段
        d_segs = []
        idx = 0
        for _, t in r_tensors:
            n = t.numel()
            d_segs.append(delta_flat[idx:idx+n])
            idx += n
        d_norms = np.array([ float(seg.view(-1).norm()) for seg in d_segs ], dtype=np.float64)
    except Exception as e:
        print(f"Δθ 重建失败: {e}")

    # 排序并打印
    order = np.argsort(-(d_norms if d_norms is not None else r_norms))
    top = min(10, len(order))

    print("\n== Top10 ==")
    if d_norms is not None:
        print(f"{'rank':>4}  {'layer':<50}  {'r_norm':>12}  {'Δθ_norm':>12}  {'ratio(Δθ/r)':>12}")
        for i in range(top):
            idx = int(order[i])
            rn = r_norms[idx]
            dn = d_norms[idx]
            ratio = float(dn / rn) if rn > 0 else float('nan')
            print(f"{i+1:>4}  {names[idx]:<50}  {rn:>12.6g}  {dn:>12.6g}  {ratio:>12.6g}")
    else:
        print(f"{'rank':>4}  {'layer':<50}  {'r_norm':>12}")
        for i in range(top):
            idx = int(order[i])
            rn = r_norms[idx]
            print(f"{i+1:>4}  {names[idx]:<50}  {rn:>12.6g}")

    # 全局统计
    print("\n== 全局统计 ==")
    print(f"r  : count={r_norms.size} mean={float(np.mean(r_norms)):.6g} median={float(np.median(r_norms)):.6g} min={float(np.min(r_norms)):.6g} max={float(np.max(r_norms)):.6g}")
    if d_norms is not None:
        print(f"Δθ : count={d_norms.size} mean={float(np.mean(d_norms)):.6g} median={float(np.median(d_norms)):.6g} min={float(np.min(d_norms)):.6g} max={float(np.max(d_norms)):.6g}")

if __name__ == "__main__":
    main()
