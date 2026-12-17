"""U-Net constants: input encoding, channels, checkpoint and result paths."""
from pathlib import Path

from twinlitho.config import DOSE_CAP, PROCESS_NAMES

UNET_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = UNET_DIR / 'checkpoints'
DEFAULT_CHECKPOINT = CHECKPOINT_DIR / 'unet_best.pth'
UNET_RESULTS_DIR = UNET_DIR / 'results'                  # unet_training/, unet_eval/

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
N_PROCESS_PARAMS = len(PROCESS_NAMES)
UNET_IN_CHANNELS = 3 + N_PROCESS_PARAMS
UNET_OUT_CHANNELS = 1
