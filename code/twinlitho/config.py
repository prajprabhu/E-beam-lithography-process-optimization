"""Digital-twin constants (same as Challenge_statement/TwinLitho_Challenge.ipynb) and project paths."""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parents[1]              # code/: the four packages
PROJECT_DIR = CODE_DIR.parent
RESULTS_DIR = PROJECT_DIR / 'results'                     # BO results (run_bo, notebook, dashboard, benchmark)
CHALLENGE_DIR = PROJECT_DIR / 'Challenge_statement'       # challenge notebook, slides, Baseline_results/

# ----------------------------------------------------------------------------
# Simulation grid
# ----------------------------------------------------------------------------
SIZE = 80            # pixels per side; must be divisible by 16 for the 4-level U-Net
PITCH = 0.5          # nm per pixel
DOSE_CAP = 4.0       # maximum normalised dose (Process.cap)
THRESHOLD = 1.0      # hard development threshold on exposure

# Process parameters of the twin, in the order used everywhere (design vectors, U-Net channels, JSON)
PROCESS_NAMES = ('core', 'halo', 'fraction', 'gain', 'dx', 'dy', 'contrast')
