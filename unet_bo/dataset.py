"""Synthetic training data: (non-uniform dose map, process parameters) -> soft developed map.

Each sample:
  1. a random target layout from twinlitho_sim.geometry (family, seed),
  2. a random NON-UNIFORM dose map: the target's pixels are filled with doses
     in [0, 4] (design_space.random_dose_map; uniform, fully random and
     smoothed fills are all included),
  3. random process parameters drawn uniformly over their bounds,
  4. exposure from the TwinLitho forward model and the label, the soft
     developed map expit(contrast * (exposure - 1)). The hard mask
     (exposure >= 1) is stored as well.

The U-Net sees the dose map (as RGB) and the process parameters, so it has to
learn the whole process: electron scattering, drift, gain and development.

Splits use disjoint geometry seeds. 'train', 'val' and 'test' contain lines,
dots and rings; 'unseen' contains only bowties, a family never seen in
training. Generated splits are cached in DATA_DIR as .npz files.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from config import (DATA_DIR, PITCH, RANDOM_SEED, SIZE, SPLIT_SEED_OFFSET,
                    TRAIN_FAMILIES, UNSEEN_FAMILY)
from design_space import (PROCESS_NAMES, process_dict, random_dose_map, sample_generator,
                          sample_process)
from physics import BatchSimulator
from twinlitho_sim import geometry

DATA_FORMAT = 'nonuniform-v1'
CONTRAST_COL = PROCESS_NAMES.index('contrast')


def generate_split(split, n, simulator=None):
    """Simulate `n` samples for one split and return them as NumPy arrays."""
    simulator = simulator or BatchSimulator()
    offset = SPLIT_SEED_OFFSET[split]
    families = [UNSEEN_FAMILY] * n if split == 'unseen' else \
        [TRAIN_FAMILIES[i % len(TRAIN_FAMILIES)] for i in range(n)]
    geometry_seeds = offset + np.arange(n)
    targets = np.stack([geometry(f, int(s), SIZE, PITCH) for f, s in zip(families, geometry_seeds)])

    rng = np.random.default_rng(RANDOM_SEED + offset)
    generator = sample_generator(n, rng)                    # (n, 3) base, mix, smooth
    doses = np.stack([random_dose_map(t, rng, *g) for t, g in zip(targets, generator)])
    process = sample_process(n, rng)                         # (n, 7)
    exposure = simulator.exposure(doses, process_dict(process))
    soft = simulator.develop_soft(exposure, process[:, CONTRAST_COL])
    mask = simulator.develop(exposure)

    return {
        'format': np.array(DATA_FORMAT),
        'dose': doses.astype(np.float32),                   # (n, H, W) in [0, 4]
        'process': process,                                  # (n, 7) physical units
        'generator': generator,                              # (n, 3) base, mix, smooth
        'exposure': exposure.float().cpu().numpy(),         # (n, H, W), for plots
        'soft': soft.float().cpu().numpy(),                 # (n, H, W) label in [0, 1]
        'mask': mask.cpu().numpy().astype(np.uint8),        # (n, H, W) hard pattern
        'target': targets.astype(np.uint8),
        'families': np.array(families),
        'geometry_seeds': geometry_seeds,
    }


def load_or_generate(split, n, regenerate=False):
    """Load a cached split from DATA_DIR, or generate and cache it."""
    path = DATA_DIR / f'{split}_{n}.npz'
    if path.exists() and not regenerate:
        with np.load(path) as f:
            data = {k: f[k] for k in f.files}
        if str(data.get('format', '')) == DATA_FORMAT:
            return data
        print(f'Cached {path.name} has an outdated format; regenerating')
    print(f'Generating {n} {split} samples -> {path}')
    data = generate_split(split, n)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return data


class LithoDataset(Dataset):
    """Torch dataset returning (dose (H, W), process (7,), soft label (1, H, W), index).

    The 10-channel U-Net input is built on the GPU inside the model
    (unet.DoseProcessUNet), so the dataset stays small.
    """

    def __init__(self, data):
        self.data = data
        self.dose = torch.from_numpy(data['dose'])
        self.process = torch.from_numpy(data['process']).float()
        self.labels = torch.from_numpy(data['soft']).unsqueeze(1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.dose[i], self.process[i], self.labels[i], i
