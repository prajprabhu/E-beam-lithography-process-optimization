"""Bayesian-optimisation defaults (see bayes_opt.py / run_bo.py).

Uncertainty comes from process variation: every candidate is re-predicted with
N_PROCESS_SAMPLES perturbed process parameters (setpoint + antithetic pairs
within each ParamSpec.tolerance).
"""
N_PROCESS_SAMPLES = 17
BO_N_INIT = 16
BO_N_ITER = 40
BO_N_CANDIDATES = 256       # random candidates scored per iteration
BO_N_REFINE = 8             # best candidates refined by gradient ascent on EI
BO_REFINE_STEPS = 60        # Adam steps per refinement
BO_REFINE_LR = 0.05         # Adam learning rate (dose units / unit-cube units)
BO_LOCAL_DOSE_SIGMA = 0.3   # per-pixel noise of local candidates (dose units)
BO_LOCAL_PROCESS_SIGMA = 0.08   # local process moves (unit-cube units)
BO_XI = 0.01                # EI exploration margin, in units of (1 - soft IoU)
