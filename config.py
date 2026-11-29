"""Shared settings for the acoustic metamaterial demo."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 42
GRID = 24
QUADRANT = GRID // 2
RHO_B = 10.0
KAPPA_B = 10.0
K_POINTS_PER_SEGMENT = 8
N_BANDS = 8
SAMPLES = 4000
EPOCHS = 12
BATCH_SIZE = 64
DIFFUSION_STEPS = 200
LEARNING_RATE = 2e-4
GUIDANCE = 2.0
DATA_PATH = ROOT / "data.npz"
MODEL_PATH = ROOT / "model.pt"
OUTPUT = ROOT / "figures"
OUTPUT.mkdir(exist_ok=True)
