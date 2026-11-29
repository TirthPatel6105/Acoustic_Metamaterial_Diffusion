"""Idealized scalar finite-difference Bloch solver on a periodic square."""
import numpy as np
from scipy.linalg import eigh
from config import GRID, RHO_B, KAPPA_B, K_POINTS_PER_SEGMENT, N_BANDS


def mirror(q):
    """Mirror a quadrant into an x/y symmetric unit cell."""
    return np.block([[q, q[:, ::-1]], [q[::-1], q[::-1, ::-1]]])


def k_path(n=None):
    n = K_POINTS_PER_SEGMENT if n is None else n
    g, x, m = np.array([0., 0.]), np.array([np.pi, 0.]), np.array([np.pi, np.pi])
    segs = [np.linspace(g, x, n, endpoint=False), np.linspace(x, m, n, endpoint=False), np.linspace(m, g, n)]
    return np.concatenate(segs)


def band_structure(image, n=None):
    """Return normalized lowest bands along Gamma-X-M-Gamma."""
    image = np.asarray(image, dtype=float)
    if image.shape != (GRID, GRID):
        raise ValueError(f"Expected {(GRID, GRID)}, got {image.shape}")
    rho = 1 + image * (RHO_B - 1)
    kap = 1 + image * (KAPPA_B - 1)
    invrho = 1 / rho
    # Matrix assembled by fluxes; wrapped links carry the Bloch phase.
    nk = GRID * GRID
    bands = []
    for kx, ky in k_path(n):
        a = np.zeros((nk, nk), dtype=np.complex128)
        for y in range(GRID):
            for x in range(GRID):
                i = y * GRID + x
                for dx, dy, phase in ((1, 0, np.exp(1j * kx)), (0, 1, np.exp(1j * ky))):
                    xx, yy = (x + dx) % GRID, (y + dy) % GRID
                    j = yy * GRID + xx
                    face = GRID ** 2 * 2 * invrho[y, x] * invrho[yy, xx] / (invrho[y, x] + invrho[yy, xx])
                    # Neighbor links crossing the boundary get Bloch factors.
                    ph = phase if (dx and x == GRID - 1) or (dy and y == GRID - 1) else 1.0
                    a[i, i] += face
                    a[j, j] += face
                    a[i, j] -= face * ph
                    a[j, i] -= face * np.conj(ph)
        mass = 1 / kap.ravel()
        h = a / np.sqrt(mass[:, None] * mass[None, :])
        vals = eigh(h, subset_by_index=[0, N_BANDS - 1], eigvals_only=True, check_finite=False)
        bands.append(np.sqrt(np.maximum(vals, 0)) / (2 * np.pi))
    return np.asarray(bands).T


def response(image, n=None):
    """Largest complete gap across bands 1-6; returns width, center and bands."""
    bands = band_structure(image, n)
    gaps = []
    for i in range(min(6, bands.shape[0] - 1)):
        low, high = np.max(bands[i]), np.min(bands[i + 1])
        if high > low:
            width = (high - low) / max((high + low) / 2, 1e-8)
            gaps.append((width, (high + low) / 2))
    if not gaps:
        return 0.0, 0.0, bands
    width, center = max(gaps)
    return (width, center, bands) if width >= 1e-3 else (0.0, 0.0, bands)
