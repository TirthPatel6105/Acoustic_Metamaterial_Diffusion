"""Small conditional DDPM and U-Net for 12x12 binary quadrants."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from config import DIFFUSION_STEPS


class TinyUNet(nn.Module):
    def __init__(self, cond_mean=(0., 0.), cond_std=(1., 1.)):
        super().__init__()
        self.register_buffer("cond_mean", torch.tensor(cond_mean, dtype=torch.float32))
        self.register_buffer("cond_std", torch.tensor(cond_std, dtype=torch.float32).clamp_min(1e-5))
        self.time = nn.Sequential(nn.Linear(32, 96), nn.SiLU(), nn.Linear(96, 96))
        self.cond = nn.Sequential(nn.Linear(2, 96), nn.SiLU(), nn.Linear(96, 96))
        self.inp = nn.Conv2d(1, 32, 3, padding=1)
        self.down = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.mid = nn.Conv2d(64, 64, 3, padding=1)
        self.up = nn.Conv2d(96, 32, 3, padding=1)
        self.out = nn.Conv2d(32, 1, 3, padding=1)

    def emb(self, t):
        half = 16
        scale = torch.exp(torch.arange(half, device=t.device) * (-math.log(10000) / (half - 1)))
        x = t.float()[:, None] * scale[None]
        return torch.cat([x.sin(), x.cos()], dim=1)

    def forward(self, x, t, condition):
        c = (condition - self.cond_mean) / self.cond_std
        e = self.time(self.emb(t)) + self.cond(c)
        a = F.silu(self.inp(x) + e[:, :32, None, None])
        b = F.silu(self.down(a) + e[:, 32:, None, None])
        b = F.silu(self.mid(b) + e[:, 32:, None, None])
        b = F.interpolate(b, size=a.shape[-2:], mode="nearest")
        return self.out(F.silu(self.up(torch.cat([a, b], dim=1)) + e[:, :32, None, None]))


class DDPM:
    def __init__(self, model, steps=DIFFUSION_STEPS):
        self.model, self.steps = model, steps
        self.beta = torch.linspace(1e-4, 0.02, steps)
        self.alpha = 1 - self.beta
        self.abar = torch.cumprod(self.alpha, 0)

    def loss(self, x, cond):
        b = len(x); t = torch.randint(self.steps, (b,), device=x.device)
        noise = torch.randn_like(x); a = self.abar.to(x.device)[t, None, None, None]
        noisy = a.sqrt() * x + (1 - a).sqrt() * noise
        dropped = cond * (torch.rand(b, device=x.device) >= 0.1)[:, None]
        return F.mse_loss(self.model(noisy, t, dropped), noise)

    @torch.no_grad()
    def sample(self, cond, guidance=2.0):
        device = next(self.model.parameters()).device
        cond = cond.to(device); x = torch.randn(len(cond), 1, 12, 12, device=device)
        beta, alpha, abar = self.beta.to(device), self.alpha.to(device), self.abar.to(device)
        for i in reversed(range(self.steps)):
            t = torch.full((len(x),), i, device=device, dtype=torch.long)
            eps0 = self.model(x, t, torch.zeros_like(cond))
            eps1 = self.model(x, t, cond)
            eps = eps0 + guidance * (eps1 - eps0)
            x = (x - beta[i] / (1 - abar[i]).sqrt() * eps) / alpha[i].sqrt()
            if i:
                x += beta[i].sqrt() * torch.randn_like(x)
        return x
