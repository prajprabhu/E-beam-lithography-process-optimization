"""Dataset constants: synthetic split sizes and seeds, cache location."""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / 'unet' / 'data'   # cached synthetic datasets (.npz)

# Geometry seeds are offset per split so layouts never repeat across splits.
# 'unseen' uses a geometry family never seen in training.
TRAIN_FAMILIES = ('lines', 'dots', 'rings')
UNSEEN_FAMILY = 'bowtie'
SPLIT_SEED_OFFSET = {'train': 0, 'val': 100_000, 'test': 200_000, 'unseen': 300_000}
DEFAULT_SPLIT_SIZES = {'train': 12000, 'val': 1000, 'test': 1000, 'unseen': 500}
RANDOM_SEED = 2026
