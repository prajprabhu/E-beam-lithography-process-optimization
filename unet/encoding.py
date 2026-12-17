"""U-Net input encoding: RGB dose image + one constant channel per process parameter.

The dose map becomes a "coloured image" by mapping it through a colormap with
a FIXED range [DOSE_VMIN, DOSE_VMAX], so a given colour always means the same
dose. Each process parameter (core, halo, fraction, gain, dx, dy, contrast) is
appended as a constant channel scaled to [0, 1] over its bounds:

    input = [R, G, B, core, halo, fraction, gain, dx, dy, contrast]   (10 channels)

Everything here is differentiable with respect to both the dose map and the
process parameters: the colormap lookup interpolates linearly between the
COLORMAP_LEVELS table entries. This lets BO optimise its acquisition function
by gradient ascent through the U-Net, pixel by pixel.
"""
import numpy as np
import torch
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap

from unet.config import (COLORMAP, COLORMAP_LEVELS, DOSE_VMAX, DOSE_VMIN, EXPOSURE_VMAX, EXPOSURE_VMIN,
                         N_PROCESS_PARAMS)
from bo.design_space import PROCESS_HIGH, PROCESS_LOW, PROCESS_NAMES

assert len(PROCESS_NAMES) == N_PROCESS_PARAMS
_LUT_CACHE = {}


def _lut(device):
    """(LEVELS, 3) float32 RGB lookup table on the requested device (cached)."""
    key = str(device)
    if key not in _LUT_CACHE:
        base = colormaps[COLORMAP]
        fine = LinearSegmentedColormap.from_list(
            f'{COLORMAP}_fine', base(np.linspace(0, 1, base.N)), N=COLORMAP_LEVELS)
        rgb = fine(np.linspace(0, 1, COLORMAP_LEVELS))[:, :3]
        _LUT_CACHE[key] = torch.as_tensor(rgb, dtype=torch.float32, device=device)
    return _LUT_CACHE[key]


def to_rgb(values, vmin, vmax):
    """(B, H, W) tensor -> (B, 3, H, W) RGB via the colormap, differentiable.

    Values are scaled to [0, 1] over [vmin, vmax] and the lookup table is
    linearly interpolated between neighbouring entries.
    """
    x = ((values.float() - vmin) / (vmax - vmin)).clamp(0, 1) * (COLORMAP_LEVELS - 1)
    i0 = x.detach().floor().clamp(max=COLORMAP_LEVELS - 2).long()
    w = (x - i0).unsqueeze(-1)
    lut = _lut(values.device)
    rgb = lut[i0] * (1 - w) + lut[i0 + 1] * w
    return rgb.permute(0, 3, 1, 2).contiguous()


def dose_to_rgb(dose):
    return to_rgb(dose, DOSE_VMIN, DOSE_VMAX)


def process_channels(process, shape):
    """(B, 7) physical process values -> (B, 7, H, W) constant maps scaled to [0, 1]."""
    lo = torch.as_tensor(PROCESS_LOW, dtype=torch.float32, device=process.device)
    hi = torch.as_tensor(PROCESS_HIGH, dtype=torch.float32, device=process.device)
    scaled = (process.float() - lo) / (hi - lo)
    return scaled[:, :, None, None].expand(-1, -1, *shape)


def make_unet_input(dose, process):
    """(B, H, W) dose maps + (B, 7) process vectors -> (B, 10, H, W) float32 U-Net input."""
    rgb = dose_to_rgb(dose)
    return torch.cat([rgb, process_channels(process, rgb.shape[-2:])], dim=1)


def encoding_spec():
    """Settings that must match between training and inference (stored in checkpoints)."""
    return {'input': 'dose_rgb+process', 'dose_range': [DOSE_VMIN, DOSE_VMAX], 'colormap': COLORMAP,
            'levels': COLORMAP_LEVELS, 'process_names': list(PROCESS_NAMES),
            'process_low': PROCESS_LOW.tolist(), 'process_high': PROCESS_HIGH.tolist()}


# -- plotting helpers -------------------------------------------------------
def dose_to_rgb_numpy(dose):
    """(H, W) numpy dose map -> (H, W, 3) numpy RGB."""
    return dose_to_rgb(torch.as_tensor(np.asarray(dose, dtype=np.float32))[None])[0].permute(1, 2, 0).numpy()


def exposure_to_rgb_numpy(exposure):
    """(H, W) numpy exposure map -> (H, W, 3) numpy RGB (fixed range 0 to 5)."""
    t = torch.as_tensor(np.asarray(exposure, dtype=np.float32))[None]
    return to_rgb(t, EXPOSURE_VMIN, EXPOSURE_VMAX)[0].permute(1, 2, 0).numpy()
