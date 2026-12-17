"""Design variables: a non-uniform dose map plus the process parameters.

Design = (dose map, process vector)
  * dose map : one dose value in [0, DOSE_CAP] for every pixel of the target
               (pixels outside the target stay 0);
  * process  : core, halo, fraction, gain, dx, dy, contrast.

Process bounds stretch reasonably around the values used in
Challenge_statement/TwinLitho_Challenge.ipynb (SEM PMMA/Si preset, dx=2, dy=-1, contrast 12).
`tolerance` is the half-width of random process variation around a setpoint;
it is how the BO surrogate builds its uncertainty (unet/surrogate.py).

Random dose maps (training data and the BO starting design) come from
`random_dose_map`, which fills the target's pixels with values in [0, 4]:
    dose = (1 - mix) * base + mix * field
where `field` is an independent uniform(0, 4) value per pixel, optionally
smoothed over `smooth` pixels and rescaled back to [0, 4]. mix = 1, smooth = 0
is a fully random fill; mix = 0 is the uniform dose `base * target`.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from twinlitho.config import DOSE_CAP, PROCESS_NAMES as TWIN_PROCESS_NAMES


@dataclass(frozen=True)
class ParamSpec:
    name: str
    low: float
    high: float
    nominal: float          # value used in TwinLitho_Challenge.ipynb
    tolerance: float        # half-width of process variation for BO uncertainty
    integer: bool = False
    unit: str = ''
    description: str = ''

    @property
    def n_levels(self):
        """Number of admissible values of an integer parameter."""
        return int(round(self.high - self.low)) + 1


PROCESS_SPECS = (
    ParamSpec('core', 0.5, 2.0, 1.1, 0.15, unit='nm', description='forward-scatter Gaussian sigma'),
    ParamSpec('halo', 8.0, 22.0, 13.0, 1.5, unit='nm', description='backscatter Gaussian sigma'),
    ParamSpec('fraction', 0.05, 0.35, 0.18, 0.03, description='fraction of energy in the halo'),
    ParamSpec('gain', 0.8, 1.2, 1.0, 0.05, description='global dose-calibration factor'),
    ParamSpec('dx', -4, 4, 2, 1, integer=True, unit='px', description='beam drift along x'),
    ParamSpec('dy', -4, 4, -1, 1, integer=True, unit='px', description='beam drift along y'),
    ParamSpec('contrast', 8.0, 20.0, 12.0, 2.0, description='slope of the soft development sigmoid'),
)
PROCESS_NAMES = tuple(s.name for s in PROCESS_SPECS)
assert PROCESS_NAMES == TWIN_PROCESS_NAMES, 'keep PROCESS_SPECS in the order of twinlitho.config.PROCESS_NAMES'
SPEC_BY_NAME = {s.name: s for s in PROCESS_SPECS}
PROCESS_LOW = np.array([s.low for s in PROCESS_SPECS])
PROCESS_HIGH = np.array([s.high for s in PROCESS_SPECS])
NOMINAL_PROCESS = np.array([s.nominal for s in PROCESS_SPECS])
NOMINAL_DOSE = 1.6          # uniform dose level used in the challenge notebook

# Parameters of the random dose-map generator (used for data and the BO start).
GENERATOR_SPECS = (
    ParamSpec('base', 0.5, DOSE_CAP, 1.6, 0.0, description='mean dose level'),
    ParamSpec('mix', 0.0, 1.0, 0.0, 0.0, description='share of the random per-pixel field'),
    ParamSpec('smooth', 0.0, 4.0, 0.0, 0.0, unit='px', description='correlation length of the field'),
)


# ----------------------------------------------------------------------------
# Process parameters
# ----------------------------------------------------------------------------
def process_dict(process):
    """(n, 7) array -> {name: (n,) array} for the simulator."""
    process = np.atleast_2d(process)
    return {name: process[:, i] for i, name in enumerate(PROCESS_NAMES)}


def clip_process(process):
    """Clip process vectors to the bounds and round the integer drifts."""
    process = np.clip(np.array(process, dtype=float, copy=True), PROCESS_LOW, PROCESS_HIGH)
    for i, s in enumerate(PROCESS_SPECS):
        if s.integer:
            process[..., i] = np.round(process[..., i])
    return process


def sample_process(n, rng):
    """Uniform random process vectors inside the bounds (for training data)."""
    cols = [rng.integers(int(s.low), int(s.high) + 1, size=n).astype(float) if s.integer
            else rng.uniform(s.low, s.high, size=n) for s in PROCESS_SPECS]
    return np.stack(cols, axis=1)


def process_variation_offsets(n_samples, rng, scale=1.0):
    """Antithetic random offsets (n_samples, 7) used to perturb a process setpoint.

    Row 0 is all zeros (the setpoint itself); the other rows come in +/-
    pairs, which keeps the variation symmetric about the setpoint. Continuous
    parameters draw from uniform(-tol, tol) * scale, integer ones an integer in
    [-round(tol*scale), +round(tol*scale)]. Use an odd n_samples.
    """
    n_pairs = (n_samples - 1) // 2
    draws = np.zeros((n_pairs, len(PROCESS_SPECS)))
    for i, s in enumerate(PROCESS_SPECS):
        half = s.tolerance * scale
        if half <= 0:
            continue
        if s.integer:
            k = int(round(half))
            draws[:, i] = rng.integers(-k, k + 1, size=n_pairs)
        else:
            draws[:, i] = rng.uniform(-half, half, size=n_pairs)
    offsets = np.zeros((n_samples, len(PROCESS_SPECS)))
    offsets[1:1 + 2 * n_pairs:2] = draws
    offsets[2:2 + 2 * n_pairs:2] = -draws
    return offsets


class ProcessSpace:
    """Unit-cube <-> physical mapping of the process parameters for BO.

    Parameters in `fixed` are held constant. Integer drifts use equal-width
    bins in the unit cube, so every level is equally likely under sampling.
    """

    def __init__(self, fixed=None):
        fixed = {k: float(v) for k, v in (fixed or {}).items()}
        unknown = set(fixed) - set(PROCESS_NAMES)
        if unknown:
            raise ValueError(f'Unknown parameter(s) to fix: {sorted(unknown)}')
        for name, value in fixed.items():
            s = SPEC_BY_NAME[name]
            if not s.low <= value <= s.high:
                raise ValueError(f'{name}={value} outside bounds [{s.low}, {s.high}]')
        self.fixed = fixed
        self.free_specs = [s for s in PROCESS_SPECS if s.name not in fixed]
        self.names = [s.name for s in self.free_specs]
        self.dim = len(self.free_specs)

    def from_unit(self, u):
        """(n, dim) unit-cube points -> (n, 7) full process vectors."""
        u = np.clip(np.atleast_2d(u), 0.0, 1.0)
        full = np.tile(NOMINAL_PROCESS, (len(u), 1)).astype(float)
        for i, s in enumerate(PROCESS_SPECS):
            if s.name in self.fixed:
                full[:, i] = self.fixed[s.name]
                continue
            col = u[:, self.names.index(s.name)]
            full[:, i] = (s.low + np.minimum(np.floor(col * s.n_levels), s.n_levels - 1)
                          if s.integer else s.low + col * (s.high - s.low))
        return full

    def to_unit(self, full):
        """(n, 7) process vectors -> (n, dim) unit-cube points (integers at bin centres)."""
        full = np.atleast_2d(full)
        u = np.empty((len(full), self.dim))
        for j, s in enumerate(self.free_specs):
            v = full[:, PROCESS_NAMES.index(s.name)]
            u[:, j] = ((np.round(v) - s.low + 0.5) / s.n_levels if s.integer
                       else (v - s.low) / (s.high - s.low))
        return np.clip(u, 0, 1)

    def snap(self, full):
        """Project process vectors onto admissible values (bounds, integer drifts, fixed values)."""
        return self.from_unit(self.to_unit(full))

    def to_dict(self, full_row):
        return {s.name: (int(round(v)) if s.integer else float(v)) for s, v in zip(PROCESS_SPECS, full_row)}


# ----------------------------------------------------------------------------
# Dose maps
# ----------------------------------------------------------------------------
def random_dose_map(target, rng, base, mix, smooth):
    """Fill the target's 1-pixels with doses in [0, DOSE_CAP] (see module docstring)."""
    field = rng.uniform(0.0, DOSE_CAP, size=target.shape)
    if smooth >= 0.3:
        field = gaussian_filter(field, smooth, mode='reflect')
        inside = field[target > 0]
        if inside.size and inside.max() > inside.min():
            field = (field - inside.min()) / (inside.max() - inside.min()) * DOSE_CAP
    dose = (1.0 - mix) * base + mix * field
    return np.clip(dose, 0.0, DOSE_CAP) * (target > 0)


def generator_from_unit(u):
    """(n, 3) unit-cube points -> (n, 3) generator parameters (base, mix, smooth)."""
    lo = np.array([s.low for s in GENERATOR_SPECS])
    hi = np.array([s.high for s in GENERATOR_SPECS])
    return lo + np.clip(np.atleast_2d(u), 0, 1) * (hi - lo)


def sample_generator(n, rng):
    """Random generator parameters for training data.

    A quarter of the samples are uniform maps (mix = 0), a quarter are fully
    random per-pixel fills (mix = 1, no smoothing) and the rest are mixtures
    with random smoothing, so the U-Net sees uniform, noisy and structured maps.
    """
    gen = generator_from_unit(rng.uniform(size=(n, 3)))
    kind = rng.uniform(size=n)
    gen[kind < 0.25, 1] = 0.0
    full_random = (kind >= 0.25) & (kind < 0.5)
    gen[full_random, 1] = 1.0
    gen[full_random, 2] = 0.0
    return gen
