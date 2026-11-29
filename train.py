"""Train the CPU conditional diffusion model."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import time, random
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from config import *
from model import TinyUNet, DDPM


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    d = np.load(DATA_PATH)
    x = torch.tensor(d["images"], dtype=torch.float32)[:, None] * 2 - 1
    y = torch.tensor(d["targets"], dtype=torch.float32)
    order = torch.randperm(len(x)); split = max(1, int(.9 * len(x)))
    train_ids, test_ids = order[:split], order[split:]
    mean, std = y[train_ids].mean(0), y[train_ids].std(0).clamp_min(.05)
    model = TinyUNet(mean.tolist(), std.tolist())
    ddpm = DDPM(model)
    loader = DataLoader(TensorDataset(x[train_ids], y[train_ids]), batch_size=BATCH_SIZE, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    losses=[]; started=time.time(); epoch=0
    for epoch in range(EPOCHS):
        model.train(); total=0
        for bx, by in loader:
            opt.zero_grad(set_to_none=True); loss=ddpm.loss(bx, by); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); total += loss.item()*len(bx)
        losses.append(total / len(train_ids))
        print(f"Epoch {epoch+1}/{EPOCHS}: loss={losses[-1]:.4f}; elapsed={(time.time()-started)/60:.1f} min")
        if time.time()-started > 24*60:
            print("Stopping early to stay within the CPU training budget."); break
    torch.save({"model":model.state_dict(), "steps":DIFFUSION_STEPS, "mean":mean, "std":std,
                "train_ids":train_ids, "test_ids":test_ids, "seed":SEED}, MODEL_PATH)
    plt.figure(figsize=(6,4)); plt.plot(range(1,len(losses)+1),losses,marker="o")
    plt.xlabel("Epoch"); plt.ylabel("Noise prediction loss"); plt.title("Training loss")
    plt.tight_layout(); plt.savefig(OUTPUT/"loss.png",dpi=160); plt.close()
    print(f"Saved {MODEL_PATH}; {len(train_ids)} train / {len(test_ids)} test; elapsed {(time.time()-started)/60:.1f} min")


if __name__ == "__main__": main()
