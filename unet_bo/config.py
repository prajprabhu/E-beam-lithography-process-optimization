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
# Exposure -> RGB image encoding
# A FIXED colour range is essential: the U-Net must learn that a particular
# colour means "exposure = 1". Per-image auto-scaling would destroy that.
# Max possible exposure ~ gain_max * dose_max = 1.2 * 4.0 = 4.8.
# ----------------------------------------------------------------------------
EXPOSURE_VMIN = 0.0
EXPOSURE_VMAX = 5.0
COLORMAP = 'viridis'
COLORMAP_LEVELS = 4096   # interpolated LUT; 256 levels would quantise exposure to ~0.02

# U-Net input = 3 RGB exposure channels + 1 constant channel holding the
# resist contrast scaled to [0, 1] over its design range. Output = 1 channel
# (logit of the soft developed map).
UNET_IN_CHANNELS = 4
UNET_OUT_CHANNELS = 1

# ----------------------------------------------------------------------------
# Dataset splits. Geometry seeds are offset per split so layouts never repeat
# across splits. 'unseen' uses a geometry family never seen in training.
# ----------------------------------------------------------------------------
TRAIN_FAMILIES = ('lines', 'dots', 'rings')
UNSEEN_FAMILY = 'bowtie'
SPLIT_SEED_OFFSET = {'train': 0, 'val': 100_000, 'test': 200_000, 'unseen': 300_000}
DEFAULT_SPLIT_SIZES = {'train': 6000, 'val': 1000, 'test': 1000, 'unseen': 500}
RANDOM_SEED = 2026

# ----------------------------------------------------------------------------
# Bayesian optimisation defaults (see bayes_opt.py / run_bo.py)
# The surrogate's uncertainty comes from process variation: every candidate
# design is re-simulated with N_PROCESS_SAMPLES perturbed process parameters
# (within each ParamSpec.tolerance) and the U-Net predicts every mask.
# ----------------------------------------------------------------------------
N_PROCESS_SAMPLES = 17   # odd: setpoint + 8 antithetic (+/-) pairs
BO_N_INIT = 8
BO_N_ITER = 40
BO_N_CANDIDATES = 512
BO_XI = 0.01          # EI exploration margin, in units of (1 - soft IoU)
