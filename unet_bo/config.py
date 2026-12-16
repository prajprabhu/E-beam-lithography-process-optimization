"""Shared constants and paths for the U-Net surrogate + Bayesian optimisation workflow."""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths (all relative to this folder so the scripts can run from anywhere)
# ----------------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / 'data'            # cached synthetic datasets (.npz)
CHECKPOINT_DIR = PACKAGE_DIR / 'checkpoints'
RESULTS_DIR = PACKAGE_DIR / 'results'
DEFAULT_CHECKPOINT = CHECKPOINT_DIR / 'unet_best.pth'

# ----------------------------------------------------------------------------
# Simulation grid (same as TwinLitho_Challenge.ipynb)
# ----------------------------------------------------------------------------
SIZE = 80            # pixels per side; must be divisible by 16 for the 4-level U-Net
PITCH = 0.5          # nm per pixel
DOSE_CAP = 4.0       # maximum normalised dose (Process.cap)
THRESHOLD = 1.0      # hard development threshold on exposure

# ----------------------------------------------------------------------------
# Image encodings
# The U-Net input is the DOSE MAP rendered as an RGB image with a FIXED colour
# range [0, DOSE_CAP], so a colour always means the same dose. The lookup is
# linearly interpolated, which keeps it differentiable for gradient-based
# acquisition optimisation. Exposure maps are rendered the same way for plots.
# ----------------------------------------------------------------------------
COLORMAP = 'viridis'
COLORMAP_LEVELS = 4096
DOSE_VMIN, DOSE_VMAX = 0.0, DOSE_CAP
EXPOSURE_VMIN, EXPOSURE_VMAX = 0.0, 5.0     # plotting only

# U-Net input = 3 RGB dose channels + 1 constant channel per process parameter
# (core, halo, fraction, gain, dx, dy, contrast), each scaled to [0, 1] over its
# bounds. pitch and cap are fixed constants and carry no information, so they
# are not given channels. Output = 1 channel (logit of the soft developed map).
N_PROCESS_PARAMS = 7
UNET_IN_CHANNELS = 3 + N_PROCESS_PARAMS
UNET_OUT_CHANNELS = 1

# ----------------------------------------------------------------------------
# Dataset splits. Geometry seeds are offset per split so layouts never repeat
# across splits. 'unseen' uses a geometry family never seen in training.
# ----------------------------------------------------------------------------
TRAIN_FAMILIES = ('lines', 'dots', 'rings')
UNSEEN_FAMILY = 'bowtie'
SPLIT_SEED_OFFSET = {'train': 0, 'val': 100_000, 'test': 200_000, 'unseen': 300_000}
DEFAULT_SPLIT_SIZES = {'train': 12000, 'val': 1000, 'test': 1000, 'unseen': 500}
RANDOM_SEED = 2026

# ----------------------------------------------------------------------------
# Bayesian optimisation defaults (see bayes_opt.py / run_bo.py)
# Uncertainty comes from process variation: every candidate is re-predicted
# with N_PROCESS_SAMPLES perturbed process parameters (setpoint + antithetic
# pairs within each ParamSpec.tolerance).
# ----------------------------------------------------------------------------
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
