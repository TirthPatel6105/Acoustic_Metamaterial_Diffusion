"""Generate and resume a small, reproducible solver-labeled dataset."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import time
import multiprocessing as mp
import numpy as np
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import solver
from config import *

K_USED = K_POINTS_PER_SEGMENT


def design(seed, bias=False):
    rng = np.random.default_rng(seed)
    # Bias toward smooth, moderate-volume patterns when gaps are scarce.
    sigma = rng.uniform(1.4, 3.5) if bias else rng.uniform(0.7, 3.8)
    frac = rng.uniform(0.35, 0.60) if bias else rng.uniform(0.2, 0.7)
    z = gaussian_filter(rng.normal(size=(QUADRANT, QUADRANT)), sigma=sigma)
    q = (z > np.quantile(z, 1 - frac)).astype(np.uint8)
    return q


def worker(item):
    idx, bias, k_used = item
    q = design(SEED + idx * 7919, bias)
    w, c, _ = solver.response(solver.mirror(q), k_used)
    return idx, q, w, c


def main():
    global K_USED
    start = time.time()
    if DATA_PATH.exists():
        old = np.load(DATA_PATH)
        qs, ys = list(old["images"]), list(old["targets"])
        per = 1.0
        K_USED = int(old["k_points"])
        print(f"Resuming {len(qs)} saved samples")
    else:
        qs, ys = [], []
    # Benchmark the complete configured path before scheduling the dataset.
    if not qs:
        sample = solver.mirror(design(SEED))
        t0 = time.time(); solver.response(sample, K_USED); per = time.time() - t0
        print(f"Benchmark: {per:.2f} s/sample at {K_USED} k-points/segment")
        while per > 1.5 and K_USED > 2:
            K_USED = max(2, K_USED // 2)
            t0 = time.time(); solver.response(sample, K_USED); per = time.time() - t0
            print(f"Reduced k-points to {K_USED}; benchmark {per:.2f} s/sample")
        if per > 1.5:
            print("Solver remains slow; dataset size will be bounded by the 25-minute budget.")
        solver.K_POINTS_PER_SEGMENT = K_USED
    workers = max(1, min(4, (os.cpu_count() or 2) - 1))
    # Keep the run below 25 minutes even on a slow CPU; resume can continue later.
    budget = 25 * 60
    remaining_time = max(1, budget - (time.time() - start))
    estimated = max(1, int(remaining_time * workers / max(per, 0.01)))
    target_n = min(SAMPLES, max(len(qs), estimated))
    if target_n < SAMPLES:
        print(f"CPU-time estimate limits this run to {target_n} samples (resumable).")
    gap_rate = np.mean(np.asarray(ys)[:, 0] > 0) if ys else 0
    jobs = [(i, gap_rate < 0.25 and (i % 4 != 0), K_USED) for i in range(len(qs), target_n)]
    batch = max(16, workers * 4)
    with mp.Pool(workers) as pool:
        for result in tqdm(pool.imap(worker, jobs, chunksize=1), total=len(jobs), desc="Solver labels"):
            idx, q, w, c = result
            qs.append(q); ys.append((w, c))
            if len(qs) % batch == 0:
                np.savez_compressed(DATA_PATH, images=np.asarray(qs, np.uint8), targets=np.asarray(ys, np.float32), k_points=K_USED)
    np.savez_compressed(DATA_PATH, images=np.asarray(qs, np.uint8), targets=np.asarray(ys, np.float32), k_points=K_USED)
    valid = np.asarray(ys)[:, 0] > 0
    print(f"Saved {len(qs)} samples; gap rate {valid.mean():.1%}; elapsed {(time.time()-start)/60:.1f} min")
    if valid.mean() < 0.25:
        print("Gap fraction below 25%; biased sampling is enabled in resumed generation.")


if __name__ == "__main__":
    main()
