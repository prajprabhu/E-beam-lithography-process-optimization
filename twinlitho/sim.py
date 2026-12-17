"""TwinLitho reduced-order e-beam lithography simulator.

Copied from code cell 2 of ``Challenge_statement/TwinLitho_Challenge.ipynb`` so that scripts can
import it without executing the notebook. Only the parts needed for the
U-Net / Bayesian-optimisation workflow are kept. If the notebook simulator
changes, update this file to match.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion, convolve1d, distance_transform_edt
from scipy.special import expit


@dataclass(frozen=True)
class Process:
    """Process / tool parameters (lengths in nm, shifts in pixels)."""
    pitch: float = 0.5       # pixel size (nm)
    core: float = 1.1        # forward-scatter Gaussian sigma (nm)
    halo: float = 13.0       # backscatter Gaussian sigma (nm)
    fraction: float = 0.18   # fraction of energy in the halo
    gain: float = 1.0        # global dose-calibration factor
    contrast: float = 12.0   # sigmoid slope of soft development (unused by hard masks)
    dx: int = 0              # beam placement drift along x (pixels)
    dy: int = 0              # beam placement drift along y (pixels)
    cap: float = 4.0         # maximum allowed normalised dose


def shift(a, dx, dy):
    """Translate an array with zero outside the field."""
    h, w = a.shape
    out = np.zeros_like(a)
    if abs(dx) < w and abs(dy) < h:
        out[max(0, dy):min(h, h + dy), max(0, dx):min(w, w + dx)] = (
            a[max(0, -dy):min(h, h - dy), max(0, -dx):min(w, w - dx)])
    return out


def gaussian(sigma_pixels):
    """Normalised 1-D Gaussian kernel truncated at 4 sigma."""
    radius = int(np.ceil(4 * sigma_pixels))
    x = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (x / sigma_pixels) ** 2)
    return weights / weights.sum()


class TwinLitho:
    """Forward model: dose map -> exposure map (PSF blur, drift, gain)."""

    def __init__(self, process):
        self.process = process
        self.core = gaussian(process.core / process.pitch)
        self.halo = gaussian(process.halo / process.pitch)

    def blur(self, a):
        def separable(k):
            return convolve1d(convolve1d(a, k, axis=0, mode='constant'),
                              k, axis=1, mode='constant')
        f = self.process.fraction
        return (1 - f) * separable(self.core) + f * separable(self.halo)

    def forward(self, dose):
        p = self.process
        return p.gain * shift(self.blur(np.asarray(dose, dtype=float)), p.dx, p.dy)

    def develop(self, exposure):
        """Soft exposed-region response. Hard development thresholds at 0.5."""
        return expit(self.process.contrast * (exposure - 1))


def geometry(family, seed, size=80, pitch=0.5):
    """Random binary target layout of one family ('lines', 'dots', 'rings', 'bowtie')."""
    rng = np.random.default_rng(seed)
    y, x = (np.indices((size, size)) - (size - 1) / 2) * pitch
    x, y = x - rng.uniform(-2, 2), y - rng.uniform(-2, 2)
    width, period = rng.uniform(1.3, 4.2), rng.uniform(6, 10)
    gx = np.abs(x - period * np.round(x / period))
    gy = np.abs(y - period * np.round(y / period))
    if family == 'lines':
        mask = gx < width / 2
    elif family == 'dots':
        mask = np.hypot(gx, gy) < width / 2
    elif family == 'rings':
        mask = np.abs(np.hypot(gx, gy) - period * 0.28) < width / 3
    elif family == 'bowtie':
        u = np.abs(x) - width / 2
        mask = (u > 0) & (u < 13) & (np.abs(y) < 0.65 * u)
    else:
        raise ValueError(f'Unknown family: {family}')
    if size * pitch < 20:
        raise ValueError('Geometry requires a field of view of at least 20 nm')
    edge = size * pitch * 0.39
    return (mask & (np.abs(x) < edge) & (np.abs(y) < edge)).astype(float)


def metrics(mask, target, pitch):
    """IoU, Dice and symmetric mean contour distance (nm) between two binary masks."""
    mask, target = np.asarray(mask, bool), np.asarray(target, bool)
    union = np.count_nonzero(mask | target)
    overlap = np.count_nonzero(mask & target)
    total = mask.sum() + target.sum()
    a = mask ^ binary_erosion(mask)
    b = target ^ binary_erosion(target)
    cd = np.nan  # undefined when either contour is absent
    if a.any() and b.any():
        cd = pitch * (distance_transform_edt(~a)[b].mean()
                      + distance_transform_edt(~b)[a].mean()) * 0.5
    return {'IoU': overlap / union if union else 1.0,
            'Dice': 2 * overlap / total if total else 1.0,
            'edge_nm': float(cd)}
