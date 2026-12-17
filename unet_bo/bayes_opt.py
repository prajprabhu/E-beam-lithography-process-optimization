"""Bayesian optimisation over a dose IMAGE and the process parameters.

The design is a full dose map (one value in [0, 4] for every target pixel,
about 1000 to 2000 free values) plus the process vector. A Gaussian process
cannot model that many inputs, but the U-Net surrogate can: it predicts the
developed map for any dose image, and because it is differentiable, the
acquisition function can be optimised by gradient ascent pixel by pixel.

Loop
  1. Starting design (DoE): the notebook setting (uniform dose 1.6, nominal
     process) plus scrambled-Sobol points over the dose-map generator
     (base level, random share, smoothing) and the free process parameters.
     Each design is observed with the `observer` (physics twin by default).
  2. Every iteration:
       a. candidate pool: random designs from the generator (exploration)
          and noisy copies of the best design so far (exploitation);
       b. the surrogate gives mu and sigma of f = 1 - soft IoU under process
          variation for every candidate;
       c. Expected Improvement over the best observation f_best (minimisation):
              EI = (f_best - mu - xi) Phi(z) + sigma phi(z),
              z  = (f_best - mu - xi) / sigma;
       d. the BO_N_REFINE candidates with the largest EI are improved by
          gradient ascent on log EI through the U-Net, with respect to every
          dose pixel and the free process parameters (projected onto the
          bounds; dx, dy are rounded afterwards);
       e. the design with the largest EI is observed and f_best is updated.
"""
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.stats import norm, qmc

from config import DOSE_CAP
from design_space import (NOMINAL_DOSE, NOMINAL_PROCESS, PROCESS_NAMES, generator_from_unit,
                          random_dose_map)


def expected_improvement(mu, sigma, f_best, xi=0.0):
    """Expected Improvement for MINIMISATION under a Gaussian N(mu, sigma^2) (NumPy)."""
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    improvement = f_best - mu - xi
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.where(sigma > 0, improvement / sigma, 0.0)
    ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
    return np.where(sigma > 0, ei, np.maximum(improvement, 0.0))


def expected_improvement_torch(mu, sigma, f_best, xi=0.0):
    """Differentiable EI for minimisation (torch tensors)."""
    sigma = sigma.clamp(min=1e-6)
    improvement = f_best - mu - xi
    z = improvement / sigma
    normal = torch.distributions.Normal(0.0, 1.0)
    return improvement * normal.cdf(z) + sigma * torch.exp(normal.log_prob(z))


@dataclass
class BOHistory:
    """Everything observed during one BO run (one entry per observed design)."""
    dose: list = field(default_factory=list)       # (H, W) dose maps
    process: list = field(default_factory=list)    # (7,) process vectors
    phase: list = field(default_factory=list)      # 'nominal' | 'init' | 'ei'
    f_obs: list = field(default_factory=list)      # observed mean 1 - soft IoU
    f_obs_std: list = field(default_factory=list)
    f_mean: list = field(default_factory=list)     # surrogate mean at that design
    f_std: list = field(default_factory=list)      # surrogate std at that design
    ei: list = field(default_factory=list)         # EI value when chosen (nan for init)
    refined: list = field(default_factory=list)    # True if chosen after gradient refinement
    n_init: int = 0

    def best_index(self):
        return int(np.argmin(self.f_obs))

    def as_dict(self):
        return {k: (np.array(v) if isinstance(v, list) else v) for k, v in self.__dict__.items()}


class ImageBO:
    """EI-driven search over (dose image, process vector).

    target    : (H, W) binary target; dose is allowed only on its pixels
    pspace    : design_space.ProcessSpace (free / fixed process parameters)
    surrogate : RobustIoUObjective with the U-Net model (mu, sigma, gradients)
    observer  : RobustIoUObjective used to "measure" chosen designs
    """

    def __init__(self, target, pspace, surrogate, observer, n_init=16, n_iter=40, n_candidates=256,
                 n_refine=8, refine_steps=60, refine_lr=0.05, local_dose_sigma=0.3,
                 local_process_sigma=0.08, xi=0.01, seed=0):
        self.target = np.asarray(target, dtype=float)
        self.mask = self.target > 0
        self.pspace, self.surrogate, self.observer = pspace, surrogate, observer
        self.n_init, self.n_iter, self.n_candidates = n_init, n_iter, n_candidates
        self.n_refine, self.refine_steps, self.refine_lr = n_refine, refine_steps, refine_lr
        self.local_dose_sigma, self.local_process_sigma = local_dose_sigma, local_process_sigma
        self.xi = xi
        self.rng = np.random.default_rng(seed)
        self.history = BOHistory()

    # -- designs ----------------------------------------------------------------
    def _sobol(self, n, d):
        m = int(np.ceil(np.log2(max(n, 2))))
        return qmc.Sobol(d=d, scramble=True, seed=self.rng).random_base2(m)[:n]

    def _random_designs(self, n):
        """Dose maps from the generator and process vectors, from Sobol points (exploration)."""
        u = self._sobol(n, 3 + self.pspace.dim)
        gen = generator_from_unit(u[:, :3])
        doses = np.stack([random_dose_map(self.target, self.rng, *g) for g in gen])
        return doses, self.pspace.from_unit(u[:, 3:])

    def _local_designs(self, n):
        """Noisy copies of the best observed design (exploitation)."""
        best = self.history.best_index()
        d0, p0 = self.history.dose[best], self.history.process[best]
        noise = self.rng.normal(0, self.local_dose_sigma, (n,) + d0.shape)
        doses = np.clip(d0[None] + noise, 0, DOSE_CAP) * self.mask
        u = self.pspace.to_unit(np.tile(p0, (n, 1)))
        u = u + self.rng.normal(0, self.local_process_sigma, u.shape)
        return doses, self.pspace.from_unit(u)

    def _observe(self, doses, processes, phase, ei=None, refined=None):
        f_obs, f_obs_std, _ = self.observer.evaluate(doses, processes)
        f_mean, f_std, _ = self.surrogate.evaluate(doses, processes)
        h = self.history
        for i in range(len(processes)):
            h.dose.append(np.asarray(doses[i], dtype=np.float32))
            h.process.append(np.asarray(processes[i], dtype=float))
            h.phase.append(phase)
            h.f_obs.append(float(f_obs[i]))
            h.f_obs_std.append(float(f_obs_std[i]))
            h.f_mean.append(float(f_mean[i]))
            h.f_std.append(float(f_std[i]))
            h.ei.append(float('nan') if ei is None else float(ei[i]))
            h.refined.append(bool(refined[i]) if refined is not None else False)

    # -- gradient refinement of the acquisition -----------------------------------
    def _refine(self, doses, processes, f_best):
        """Gradient ascent on log EI w.r.t. every dose pixel and the free process parameters."""
        dev = self.surrogate.model.device
        mask = torch.as_tensor(self.mask, device=dev)
        dose = torch.tensor(np.asarray(doses, dtype=np.float32), device=dev, requires_grad=True)
        base = torch.as_tensor(np.asarray(processes, dtype=np.float32), device=dev)
        params = [dose]
        if self.pspace.dim:
            u = torch.tensor(self.pspace.to_unit(processes), dtype=torch.float32, device=dev, requires_grad=True)
            lo = torch.as_tensor([s.low for s in self.pspace.free_specs], dtype=torch.float32, device=dev)
            hi = torch.as_tensor([s.high for s in self.pspace.free_specs], dtype=torch.float32, device=dev)
            cols = torch.as_tensor([PROCESS_NAMES.index(n) for n in self.pspace.names], device=dev)
            params.append(u)
        opt = torch.optim.Adam(params, lr=self.refine_lr)
        for _ in range(self.refine_steps):
            process = base.clone()
            if self.pspace.dim:
                process[:, cols] = lo + u.clamp(0, 1) * (hi - lo)
            mu, sigma = self.surrogate.mu_sigma_torch(dose * mask, process)
            loss = -torch.log(expected_improvement_torch(mu, sigma, f_best, self.xi) + 1e-9).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                dose.clamp_(0, DOSE_CAP)
                if self.pspace.dim:
                    u.clamp_(0, 1)
        out_dose = (dose.detach() * mask).cpu().numpy()
        if self.pspace.dim:   # back to physical units; snaps dx, dy to integers
            out_process = self.pspace.from_unit(u.detach().cpu().numpy())
        else:
            out_process = np.asarray(processes, dtype=float)
        return out_dose, out_process

    # -- main loop --------------------------------------------------------------------
    def run(self, verbose=True, callback=None):
        """Run the BO loop. Optional callback(stage, bo, info) is called after the starting design
        (stage 'init') and after every EI iteration (stage 'iter', info holds the candidate pool's
        mu, sigma and EI, the chosen index and f_best before the observation). If it returns True
        the loop stops early."""
        # 1. starting design: notebook setting + Sobol points over generator and process
        nominal_dose = NOMINAL_DOSE * self.mask.astype(float)
        nominal_process = self.pspace.snap(NOMINAL_PROCESS[None])
        self._observe(nominal_dose[None], nominal_process, 'nominal')
        if self.n_init > 1:
            d, p = self._random_designs(self.n_init - 1)
            self._observe(d, p, 'init')
        self.history.n_init = len(self.history.f_obs)
        if verbose:
            print(f'Starting design: {self.history.n_init} points, best 1-softIoU = {min(self.history.f_obs):.4f}')
        if callback is not None and callback('init', self, {}):
            return self.history

        # 2. EI iterations
        for it in range(1, self.n_iter + 1):
            f_best = min(self.history.f_obs)
            n_local = self.n_candidates // 2
            d1, p1 = self._random_designs(self.n_candidates - n_local)
            d2, p2 = self._local_designs(n_local)
            doses, procs = np.concatenate([d1, d2]), np.concatenate([p1, p2])
            mu, sigma, _ = self.surrogate.evaluate(doses, procs)
            ei = expected_improvement(mu, sigma, f_best, self.xi)

            top = np.argsort(ei)[::-1][:self.n_refine]
            rd, rp = self._refine(doses[top], procs[top], f_best)
            rmu, rsigma, _ = self.surrogate.evaluate(rd, rp)
            rei = expected_improvement(rmu, rsigma, f_best, self.xi)

            all_d, all_p = np.concatenate([doses, rd]), np.concatenate([procs, rp])
            all_ei = np.concatenate([ei, rei])
            all_mu, all_sigma = np.concatenate([mu, rmu]), np.concatenate([sigma, rsigma])
            j = int(np.argmax(all_ei))
            refined = j >= len(doses)
            self._observe(all_d[j:j + 1], all_p[j:j + 1], 'ei', ei=all_ei[j:j + 1], refined=[refined])
            if verbose:
                params = self.pspace.to_dict(all_p[j])
                print(f'iter {it:3d} | EI {all_ei[j]:.2e} | predicted {all_mu[j]:.4f} ± {all_sigma[j]:.4f} | '
                      f'observed {self.history.f_obs[-1]:.4f} | best {min(self.history.f_obs):.4f} | '
                      f'{"refined" if refined else "pool"} | mean dose {all_d[j][self.mask].mean():.2f} | '
                      + ', '.join(f'{k}={v:.3g}' for k, v in params.items()))
            if callback is not None and callback('iter', self, {
                    'iteration': it, 'f_best': f_best, 'mu': all_mu, 'sigma': all_sigma, 'ei': all_ei,
                    'chosen': j, 'n_pool': len(doses), 'refined': refined,
                    'dose': all_d[j], 'process': all_p[j]}):
                break
        return self.history
