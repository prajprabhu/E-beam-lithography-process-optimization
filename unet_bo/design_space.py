"""Design variables: uniform dose level + process parameters.

The same ranges are used for
  * sampling the U-Net training data (so BO never leaves the training domain), and
  * the box constraints of the Bayesian optimisation.

Bounds stretch reasonably around the values used in TwinLitho_Challenge.ipynb
(SEM PMMA/Si preset with dx=2, dy=-1, uniform dose 1.6). For reference, the
notebook presets span core 0.55-1.1 nm, halo 13-20 nm, fraction 0.09-0.22, and
its "process shift" test uses core 1.35 nm, gain 0.87, dx 4.

`tolerance` is the half-width of random process variation around a setpoint.
It is NOT a bound: it is how the BO surrogate builds its uncertainty
(see surrogate.RobustIoUSurrogate). The dose level is treated as exact.

`contrast` does not affect the exposure; it sets the steepness of the soft
development sigmoid expit(contrast * (exposure - 1)), which is the U-Net's
target. It is given to the U-Net as an extra input channel (encoding.py).
"""
from dataclasses import dataclass

import numpy as np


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


PARAM_SPECS = (
    ParamSpec('dose', 0.5, 4.0, 1.6, 0.0, unit='norm.',
              description='uniform dose level; dose map = dose x target (<= cap 4.0)'),
    ParamSpec('core', 0.5, 2.0, 1.1, 0.15, unit='nm',
              description='forward-scatter Gaussian sigma'),
    ParamSpec('halo', 8.0, 22.0, 13.0, 1.5, unit='nm',
              description='backscatter Gaussian sigma'),
    ParamSpec('fraction', 0.05, 0.35, 0.18, 0.03,
              description='fraction of energy in the backscatter halo'),
    ParamSpec('gain', 0.8, 1.2, 1.0, 0.05,
              description='global dose-calibration factor'),
    ParamSpec('dx', -4, 4, 2, 1, integer=True, unit='px',
              description='beam drift along x (1 px = 0.5 nm)'),
    ParamSpec('dy', -4, 4, -1, 1, integer=True, unit='px',
              description='beam drift along y (1 px = 0.5 nm)'),
    ParamSpec('contrast', 8.0, 20.0, 12.0, 2.0,
              description='resist contrast: slope of the soft development sigmoid'),
)
PARAM_NAMES = tuple(s.name for s in PARAM_SPECS)
SPEC_BY_NAME = {s.name: s for s in PARAM_SPECS}
CONTRAST_RANGE = (SPEC_BY_NAME['contrast'].low, SPEC_BY_NAME['contrast'].high)


def matrix_to_dict(full):
    """(n, len(PARAM_NAMES)) array -> {name: (n,) array} for the simulator."""
    full = np.atleast_2d(full)
    return {name: full[:, i] for i, name in enumerate(PARAM_NAMES)}


def clip_full(full):
    """Clip a full parameter matrix to the bounds and round integer columns."""
    full = np.array(full, dtype=float, copy=True)
    for i, s in enumerate(PARAM_SPECS):
        col = np.clip(full[..., i], s.low, s.high)
        full[..., i] = np.round(col) if s.integer else col
    return full


def sample_full(n, rng):
    """Uniform random samples of ALL parameters inside the bounds (for training data)."""
    cols = []
    for s in PARAM_SPECS:
        if s.integer:
            cols.append(rng.integers(int(s.low), int(s.high) + 1, size=n).astype(float))
        else:
            cols.append(rng.uniform(s.low, s.high, size=n))
    return np.stack(cols, axis=1)


def process_variation_offsets(n_samples, rng, scale=1.0):
    """Antithetic random offsets (n_samples, n_params) used to perturb a setpoint.

    Row 0 is all zeros, so the nominal setpoint itself is always one of the
    samples. The remaining rows come in +/- pairs (antithetic sampling): every
    random offset is followed by its exact negative. This makes the variation
    symmetric about the setpoint, so the optimiser cannot "exploit" a lopsided
    random draw (e.g. more +1 than -1 px drifts) by shifting the setpoint.
    Continuous parameters draw from uniform(-tol, tol) * scale; integer
    parameters draw an integer in [-round(tol*scale), +round(tol*scale)].
    Use an odd n_samples; an even one leaves one extra zero row.
    """
    n_pairs = (n_samples - 1) // 2
    draws = np.zeros((n_pairs, len(PARAM_SPECS)))
    for i, s in enumerate(PARAM_SPECS):
        half = s.tolerance * scale
        if half <= 0:
            continue
        if s.integer:
            k = int(round(half))
            draws[:, i] = rng.integers(-k, k + 1, size=n_pairs)
        else:
            draws[:, i] = rng.uniform(-half, half, size=n_pairs)
    offsets = np.zeros((n_samples, len(PARAM_SPECS)))
    offsets[1:1 + 2 * n_pairs:2] = draws
    offsets[2:2 + 2 * n_pairs:2] = -draws
    return offsets


class DesignSpace:
    """Maps between the BO unit hypercube [0, 1]^d and physical parameters.

    Parameters listed in `fixed` are held constant and are not optimised.
    Integer parameters use equal-width bins in the unit cube, so every level
    has the same probability under uniform sampling (plain rounding would
    halve the probability of the end levels).
    """

    def __init__(self, fixed=None):
        fixed = dict(fixed or {})
        unknown = set(fixed) - set(PARAM_NAMES)
        if unknown:
            raise ValueError(f'Unknown parameter(s) to fix: {sorted(unknown)}')
        for name, value in fixed.items():
            s = SPEC_BY_NAME[name]
            if not s.low <= value <= s.high:
                raise ValueError(f'{name}={value} outside bounds [{s.low}, {s.high}]')
        self.fixed = {k: float(v) for k, v in fixed.items()}
        self.free_specs = [s for s in PARAM_SPECS if s.name not in self.fixed]
        if not self.free_specs:
            raise ValueError('All parameters are fixed: nothing to optimise')
        self.names = [s.name for s in self.free_specs]
        self.dim = len(self.free_specs)

    # -- unit cube <-> physical --------------------------------------------
    def from_unit(self, u):
        """(n, dim) unit-cube points -> (n, dim) physical values of the free parameters."""
        u = np.clip(np.atleast_2d(u), 0.0, 1.0)
        x = np.empty_like(u, dtype=float)
        for j, s in enumerate(self.free_specs):
            if s.integer:
                level = np.minimum(np.floor(u[:, j] * s.n_levels), s.n_levels - 1)
                x[:, j] = s.low + level
            else:
                x[:, j] = s.low + u[:, j] * (s.high - s.low)
        return x

    def to_unit(self, x):
        """Inverse of from_unit (integers map to the centre of their bin)."""
        x = np.atleast_2d(x)
        u = np.empty_like(x, dtype=float)
        for j, s in enumerate(self.free_specs):
            if s.integer:
                u[:, j] = (np.round(x[:, j]) - s.low + 0.5) / s.n_levels
            else:
                u[:, j] = (x[:, j] - s.low) / (s.high - s.low)
        return u

    def snap(self, u):
        """Project unit-cube points onto admissible values (integer bin centres)."""
        return self.to_unit(self.from_unit(u))

    # -- assembling full parameter sets ------------------------------------
    def to_full(self, x):
        """(n, dim) free values -> (n, n_params) matrix incl. fixed parameters."""
        x = np.atleast_2d(x)
        full = np.empty((x.shape[0], len(PARAM_SPECS)))
        for i, s in enumerate(PARAM_SPECS):
            full[:, i] = self.fixed[s.name] if s.name in self.fixed else x[:, self.names.index(s.name)]
        return full

    def to_dict(self, x_row):
        """One free-parameter vector -> readable {name: value} incl. fixed ones."""
        full = self.to_full(x_row)[0]
        return {s.name: (int(v) if s.integer else float(v)) for s, v in zip(PARAM_SPECS, full)}

    def nominal_free(self):
        """Notebook values of the free parameters, shape (1, dim)."""
        return np.array([[s.nominal for s in self.free_specs]], dtype=float)
