"""Target layouts for BO: library families, custom bowties and uploaded images.

All targets are binary (SIZE x SIZE) float masks on the PITCH grid (80 x 80 px, 0.5 nm per px = 40 x 40 nm).
"""
import io

import numpy as np

from twinlitho.config import PITCH, SIZE
from twinlitho.sim import geometry

LIBRARY_FAMILIES = ('lines', 'dots', 'rings', 'bowtie')


def _pixels(name, nm, pitch):
    n = nm / pitch
    if abs(n - round(n)) > 1e-9 or round(n) < 1:
        raise ValueError(f'{name} must be a positive multiple of the {pitch:g} nm pixel')
    return int(round(n))


def bowtie_lines(gap_nm=1.0, line_nm=None, space_nm=1.0, length_nm=13.0, slope=0.65, size=SIZE, pitch=PITCH):
    """Centred bowtie whose two triangle tips are gap_nm apart (edge to edge).

    line_nm=None gives solid triangles. Otherwise each wing is a grating of vertical lines of width
    line_nm separated by space_nm, starting at the tip. Triangle shape as the library bowties:
    length_nm long, half-height slope x distance from the tip.
    """
    n_gap = _pixels('gap', gap_nm, pitch)
    if n_gap % 2:
        raise ValueError(f'gap must be an even number of pixels ({2 * pitch:g} nm steps) to stay centred')
    c = np.abs(np.arange(size) - (size - 1) / 2)          # column distance from the centre, pixels
    y = (np.arange(size) - (size - 1) / 2) * pitch        # row position, nm
    u = (c - n_gap / 2) * pitch                           # distance from the tip, nm
    wing = (u[None, :] > 0) & (u[None, :] < length_nm) & (np.abs(y)[:, None] < slope * u[None, :] + pitch / 2)
    if line_nm is not None:
        n_line, n_space = _pixels('line', line_nm, pitch), _pixels('space', space_nm, pitch)
        k = np.rint(c - 0.5 - n_gap / 2).astype(int)      # column index within a wing, 0 at the tip
        wing &= ((k >= 0) & (k % (n_line + n_space) < n_line))[None, :]
    return wing.astype(float)


def library_target(family, seed):
    if family not in LIBRARY_FAMILIES:
        raise ValueError(f'Unknown family {family!r}')
    return geometry(family, int(seed), SIZE, PITCH).astype(float)


def target_from_upload(filename, data, invert=False, threshold=0.5):
    """Binary SIZE x SIZE mask from an uploaded .npy array or image (png, jpg, tif, bmp).

    .npy arrays are used as stored (row 0 at the bottom, as in the saved BO results); images are flipped
    so that they appear upright. Arrays and images of any shape are resized to SIZE x SIZE (bilinear) and thresholded at
    `threshold` of their [min, max] range. Bright = pattern unless invert is set.
    """
    is_array = filename.lower().endswith('.npy')
    if is_array:
        a = np.load(io.BytesIO(data), allow_pickle=False).astype(float)
        if a.ndim == 3:
            a = a.mean(axis=-1)
        if a.ndim != 2:
            raise ValueError(f'.npy must hold a 2-D array, got shape {a.shape}')
    else:
        from PIL import Image
        img = Image.open(io.BytesIO(data))
        if img.mode in ('RGBA', 'LA') or 'transparency' in img.info:   # transparent = background
            rgba = img.convert('RGBA')
            bg = Image.new('RGBA', rgba.size, (0, 0, 0, 255) if not invert else (255, 255, 255, 255))
            img = Image.alpha_composite(bg, rgba)
        a = np.asarray(img.convert('L'), dtype=float)
    lo, hi = float(a.min()), float(a.max())
    a = (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)
    if a.shape != (SIZE, SIZE):
        from PIL import Image
        a = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((SIZE, SIZE), Image.BILINEAR),
                       dtype=float) / 255
    mask = a >= threshold
    if invert:
        mask = ~mask
    # Image rows run top to bottom while the BO plots use origin='lower' (row 0 at the bottom), so images
    # are flipped to stay upright. .npy arrays are taken as stored (same convention as the saved targets).
    return (mask if is_array else np.flipud(mask)).astype(float)
