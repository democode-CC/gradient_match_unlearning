import numpy as np
from pathlib import Path


def normalize_windows_path(path_str: str) -> Path:
    """
    Normalize a Windows-style path that may start with a leading slash.
    Example: '/c:/Users/...' -> 'c:/Users/...'
    """
    p = path_str.strip()
    if p.startswith("/"):
        p = p.lstrip("/")
    return Path(p)


def load_npy(path_str: str, use_mmap: bool = True) -> np.ndarray:
    """
    Load an .npy file. If use_mmap is True, returns a memory-mapped array for efficient reading.
    """
    path = normalize_windows_path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    mmap_mode = "r" if use_mmap else None
    arr = np.load(path, mmap_mode=mmap_mode, allow_pickle=False)
    return arr


def main():
    npy_path = "/c:/Users/14159/Desktop/初步代码结果/cords/gradmatch_results/param_grads_epoch_unknown__bn1__bias.npy"
    try:
        arr = load_npy(npy_path, use_mmap=True)
        print(f"Loaded: {npy_path}")
        print(f"Type: {type(arr)}")
        print(f"Shape: {arr.shape}")
        print(f"Dtype: {arr.dtype}")

        # Print a small preview
        rows_to_show = min(5, arr.shape[0])
        print(f"Preview (first {rows_to_show} rows):")
        print(arr[:rows_to_show])
    except Exception as e:
        print(f"Error reading npy file: {e}")


if __name__ == "__main__":
    main()