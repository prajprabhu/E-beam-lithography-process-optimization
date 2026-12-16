"""U-Net input encoding: RGB exposure image + contrast channel.

Exposure is a scalar field; it becomes a "coloured image" by mapping it through
a colormap with a FIXED range [EXPOSURE_VMIN, EXPOSURE_VMAX]. With a fixed
range, a given colour always means the same exposure, so the U-Net can learn
where exposure = 1 (the development threshold) lies. The exposure-building
process parameters (dose, core, halo, fraction, gain, dx, dy) are not fed to
the U-Net separately: they already shape the exposure image.

The resist contrast acts AFTER exposure (it sets how sharp the soft developed
map is), so the image cannot show it. It is appended as a 4th channel filled
with contrast scaled to [0, 1] over its design range.

The lookup table interpolates the colormap to COLORMAP_LEVELS entries, giving
an exposure resolution of (VMAX - VMIN) / LEVELS (about 0.001).
"""
import numpy as np
import torch
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap

from config import COLORMAP, COLORMAP_LEVELS, EXPOSURE_VMAX, EXPOSURE_VMIN
from design_space import CONTRAST_RANGE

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


def exposure_to_rgb(exposure):
    """(B, H, W) exposure tensor -> (B, 3, H, W) float32 RGB tensor in [0, 1]."""
    x = (exposure.float() - EXPOSURE_VMIN) / (EXPOSURE_VMAX - EXPOSURE_VMIN)
    idx = torch.clamp((x * COLORMAP_LEVELS).long(), 0, COLORMAP_LEVELS - 1)
    return _lut(exposure.device)[idx].permute(0, 3, 1, 2).contiguous()


def exposure_to_rgb_numpy(exposure):
    """Convenience wrapper for plotting: (H, W) numpy -> (H, W, 3) numpy."""
    rgb = exposure_to_rgb(torch.as_tensor(np.asarray(exposure))[None])
    return rgb[0].permute(1, 2, 0).numpy()


def contrast_channel(contrast, shape, device):
    """(B,) contrast values -> (B, 1, H, W) constant maps scaled to [0, 1]."""
    lo, hi = CONTRAST_RANGE
    c = (torch.as_tensor(np.array(contrast, dtype=np.float32), device=device) - lo) / (hi - lo)
    return c[:, None, None, None].expand(-1, 1, *shape)


def make_unet_input(exposure, contrast):
    """(B, H, W) exposure + (B,) contrast -> (B, 4, H, W) float32 U-Net input."""
    rgb = exposure_to_rgb(exposure)
    return torch.cat([rgb, contrast_channel(contrast, rgb.shape[-2:], rgb.device)], dim=1)


def encoding_spec():
    """Settings that must match between training and inference (stored in checkpoints)."""
    return {'vmin': EXPOSURE_VMIN, 'vmax': EXPOSURE_VMAX, 'colormap': COLORMAP,
            'levels': COLORMAP_LEVELS, 'contrast_range': list(CONTRAST_RANGE)}
