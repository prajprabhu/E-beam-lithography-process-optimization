"""Bayesian optimisation with Expected Improvement, using the U-Net as surrogate.

Loop
  1. Initial design: the notebook setpoint plus scrambled-Sobol points; each is
     observed with the `observer` (physics simulator by default).
  2. Every iteration:
       a. build a candidate pool: global Sobol points + Gaussian perturbations
          around the current best observed design (in the unit cube);
       b. the surrogate (U-Net under process variation) gives mean mu and
          std sigma of f = 1 - soft IoU for every candidate, in one GPU batch;
       c. Expected Improvement over the best observation f_best (minimisation):
              EI = (f_best - mu - xi) Phi(z) + sigma phi(z),
              z  = (f_best - mu - xi) / sigma;
       d. observe the candidate with the largest EI and update f_best.

Since the surrogate is cheap, EI is maximised by scoring a large candidate pool
instead of running a gradient optimiser. Integer parameters (dx, dy) are
handled exactly by snapping candidates to admissible values.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm, qmc


def expected_improvement(mu, sigma, f_best, xi=0.0):
    """Expected Improvement for MINIMISATION under a Gaussian N(mu, sigma^2).

    Where sigma = 0 the formula reduces to max(f_best - mu - xi, 0).
    """
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    improvement = f_best - mu - xi
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.where(sigma > 0, improvement / sigma, 0.0)
    ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
    return np.where(sigma > 0, ei, np.maximum(improvement, 0.0))


@dataclass
class BOHistory:
    """Everything observed during one BO run (one entry per observed design)."""
    X: list = field(default_factory=list)          # free-parameter vectors (physical units)
    phase: list = field(default_factory=list)      # 'nominal' | 'init' | 'ei'
    f_obs: list = field(default_factory=list)      # observed mean 1 - soft IoU (observer)
    f_obs_std: list = field(default_factory=list)  # observed std over process variation
    f_mean: list = field(default_factory=list)     # surrogate mean at that design
    f_std: list = field(default_factory=list)      # surrogate std at that design
    ei: list = field(default_factory=list)         # EI value when chosen (nan for init)
    n_init: int = 0

    def best_index(self):
        return int(np.argmin(self.f_obs))

    def as_dict(self):
        return {k: (np.array(v) if isinstance(v, list) else v) for k, v in self.__dict__.items()}


class ExpectedImprovementBO:
    """EI-driven search over a DesignSpace.

    Parameters
    ----------
    space       : design_space.DesignSpace
    surrogate   : RobustIoUObjective with the U-Net mask model (gives mu, sigma)
    observer    : RobustIoUObjective used to "measure" chosen designs
                  (physics simulator, or the U-Net itself for a pure-surrogate run)
    n_init      : initial points (the notebook setpoint counts as one)
    n_iter      : EI iterations
    n_candidates: candidate pool size per iteration
    local_fraction : share of the pool sampled around the incumbent
    local_scale : std of the local perturbations, in unit-cube coordinates
    xi          : exploration margin in EI
    """

    def __init__(self, space, surrogate, observer, n_init=8, n_iter=40, n_candidates=512,
                 xi=0.01, local_fraction=0.5, local_scale=0.08, include_nominal=True, seed=0):
        self.space, self.surrogate, self.observer = space, surrogate, observer
        self.n_init, self.n_iter, self.n_candidates = n_init, n_iter, n_candidates
        self.xi, self.local_fraction, self.local_scale = xi, local_fraction, local_scale
        self.include_nominal = include_nominal
        self.rng = np.random.default_rng(seed)
        self.history = BOHistory()
        self._seen = set()        # snapped unit-cube points already observed

    # -- helpers --------------------------------------------------------------
    @staticmethod
    def _key(u):
        return tuple(np.round(u, 6))

    def _sobol(self, n):
        # A fresh scrambled Sobol sequence per call (balanced for 2^m points, then trimmed).
        m = int(np.ceil(np.log2(max(n, 2))))
        return qmc.Sobol(d=self.space.dim, scramble=True, seed=self.rng).random_base2(m)[:n]

    def _observe(self, u, phase, ei=np.nan):
        """Observe the designs in unit-cube coordinates u (n, dim) and log them."""
        x = self.space.from_unit(u)
        f_obs, f_obs_std, _ = self.observer.evaluate(x)
        f_mean, f_std, _ = self.surrogate.evaluate(x)
        for i in range(len(x)):
            self._seen.add(self._key(self.space.snap(u[i:i + 1])[0]))
            h = self.history
            h.X.append(x[i]); h.phase.append(phase)
            h.f_obs.append(float(f_obs[i])); h.f_obs_std.append(float(f_obs_std[i]))
            h.f_mean.append(float(f_mean[i])); h.f_std.append(float(f_std[i]))
            h.ei.append(float(np.atleast_1d(ei)[i] if np.ndim(ei) else ei))

    def _candidate_pool(self):
        """Global Sobol points + local Gaussian moves around the incumbent, snapped and de-duplicated."""
        n_local = int(self.n_candidates * self.local_fraction)
        incumbent = self.space.to_unit(self.history.X[self.history.best_index()])
        local = np.clip(incumbent + self.rng.normal(0, self.local_scale, (n_local, self.space.dim)), 0, 1)
        pool = self.space.snap(np.vstack([self._sobol(self.n_candidates - n_local), local]))
        _, first = np.unique(np.round(pool, 6), axis=0, return_index=True)
        pool = pool[np.sort(first)]
        fresh = np.array([self._key(u) not in self._seen for u in pool])
        return pool[fresh]

    # -- main loop --------------------------------------------------------------
    def run(self, verbose=True):
        # 1. initial design
        n_sobol = self.n_init
        if self.include_nominal:
            self._observe(self.space.to_unit(self.space.nominal_free()), 'nominal')
            n_sobol -= 1
        if n_sobol > 0:
            self._observe(self.space.snap(self._sobol(n_sobol)), 'init')
        self.history.n_init = len(self.history.f_obs)
        if verbose:
            print(f'Initial design: {self.history.n_init} points, best 1-IoU = {min(self.history.f_obs):.4f}')

        # 2. EI iterations
        for it in range(1, self.n_iter + 1):
            f_best = min(self.history.f_obs)
            pool = self._candidate_pool()
            if len(pool) == 0:
                print('Candidate pool exhausted; stopping.')
                break
            mu, sigma, _ = self.surrogate.evaluate(self.space.from_unit(pool))
            ei = expected_improvement(mu, sigma, f_best, self.xi)
            j = int(np.argmax(ei))
            self._observe(pool[j:j + 1], 'ei', ei=ei[j])
            if verbose:
                params = self.space.to_dict(self.history.X[-1])
                print(f'iter {it:3d} | EI {ei[j]:.2e} | predicted {mu[j]:.4f} ± {sigma[j]:.4f} | '
                      f'observed {self.history.f_obs[-1]:.4f} | best {min(self.history.f_obs):.4f} | '
                      + ', '.join(f'{k}={v:.3g}' for k, v in params.items()))
        return self.history
