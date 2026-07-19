from pathlib import Path
import numpy as np

log_dir = Path(r"D:\GH1\nri\bsm\300\logs")

for name in [
    "out_probs_train.npy",
    "out_probs_test.npy",
    "out_edges_train.npy",
    "out_edges_test.npy",
]:
    path = log_dir / name
    arr = np.load(path, mmap_mode="r")
    print(f"{name}: shape={arr.shape}, dtype={arr.dtype}")