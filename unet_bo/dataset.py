"""Synthetic training data: (RGB exposure + contrast) -> soft developed map.

Each sample:
  1. a random target layout from twinlitho_sim.geometry (family, seed),
  2. random dose level + process parameters (including contrast) drawn
     uniformly over the design bounds (design_space.PARAM_SPECS),
  3. exposure = TwinLitho forward model of the uniform dose map dose * target,
  4. label = soft developed map expit(contrast * (exposure - 1)) in [0, 1].
     The hard mask (exposure >= 1, i.e. soft >= 0.5) is stored as well.

Splits use disjoint geometry seeds. 'train', 'val' and 'test' contain lines,
dots and rings; 'unseen' contains only bowties, a family never seen in
training, to test generalisation.

Generated splits are cached in DATA_DIR as .npz files. A cache whose
parameter list differs from design_space.PARAM_NAMES is regenerated.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from config import (DATA_DIR, PITCH, RANDOM_SEED, SIZE, SPLIT_SEED_OFFSET,
                    TRAIN_FAMILIES, UNSEEN_FAMILY)
from design_space import PARAM_NAMES, matrix_to_dict, sample_full
from encoding import make_unet_input
from physics import BatchSimulator
from twinlitho_sim import geometry

CONTRAST_COL = PARAM_NAMES.index('contrast')


def generate_split(split, n, simulator=None):
    """Simulate `n` samples for one split and return them as NumPy arrays."""
    simulator = simulator or BatchSimulator()
    offset = SPLIT_SEED_OFFSET[split]
    families = [UNSEEN_FAMILY] * n if split == 'unseen' else \
        [TRAIN_FAMILIES[i % len(TRAIN_FAMILIES)] for i in range(n)]
    geometry_seeds = offset + np.arange(n)
    targets = np.stack([geometry(f, int(s), SIZE, PITCH) for f, s in zip(families, geometry_seeds)])

    rng = np.random.default_rng(RANDOM_SEED + offset)      # parameter draws, per split
    params = sample_full(n, rng)
    exposure = simulator.exposure(targets, matrix_to_dict(params))
    soft = simulator.develop_soft(exposure, params[:, CONTRAST_COL])
    mask = simulator.develop(exposure)                      # threshold in float64

    return {
        'exposure': exposure.float().cpu().numpy(),         # (n, H, W) float32
        'soft': soft.float().cpu().numpy(),                 # (n, H, W) float32 in [0, 1]
        'mask': mask.cpu().numpy().astype(np.uint8),        # (n, H, W) {0, 1}
        'target': targets.astype(np.uint8),                 # (n, H, W) {0, 1}
        'params': params,                                   # (n, n_params)
        'param_names': np.array(PARAM_NAMES),
        'families': np.array(families),
        'geometry_seeds': geometry_seeds,
    }


def load_or_generate(split, n, regenerate=False):
    """Load a cached split from DATA_DIR, or generate and cache it."""
    path = DATA_DIR / f'{split}_{n}.npz'
    if path.exists() and not regenerate:
        with np.load(path) as f:
            data = {k: f[k] for k in f.files}
        if tuple(data['param_names']) == PARAM_NAMES and 'soft' in data:
            return data
        print(f'Cached {path.name} has an outdated format; regenerating')
    print(f'Generating {n} {split} samples -> {path}')
    data = generate_split(split, n)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return data


class LithoDataset(Dataset):
    """Torch dataset returning (input (4, H, W), soft label (1, H, W), index).

    Inputs are encoded once up front (about 600 MB for 6000 samples), so
    iterating is just tensor indexing.
    """

    def __init__(self, data):
        self.data = data
        exposure = torch.from_numpy(data['exposure'])
        contrast = data['params'][:, CONTRAST_COL]
        self.inputs = torch.cat([make_unet_input(e, c) for e, c in
                                 zip(exposure.split(1024), np.array_split(contrast, range(1024, len(contrast), 1024)))])
        self.labels = torch.from_numpy(data['soft']).unsqueeze(1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.inputs[i], self.labels[i], i
