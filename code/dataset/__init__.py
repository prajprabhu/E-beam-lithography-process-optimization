"""Datasets: synthetic U-Net train / val / test / unseen splits, BO target layouts, the challenge benchmark set.

    from dataset import load_or_generate, LithoDataset, library_target, bowtie_lines, challenge_targets
    data = load_or_generate('train', 12000)       # cached in code/unet/data/
    targets = challenge_targets('Unseen bowties')  # {(family, seed): 80 x 80 mask}

Modules
    synthetic   random layouts x random dose maps x random processes, labelled by the batched twin (LithoDataset)
    targets     BO targets: library layouts, centred bowtie with a set gap (optionally line-filled), uploads
    challenge   the challenge's 20 benchmark layouts, three conditions, nominal and shifted processes
    config      split sizes, seeds, cache folder
"""
from importlib import import_module
from typing import TYPE_CHECKING

# Public API: name -> (module, attribute). Loaded on first use, so "python -m dataset.<module>" runs cleanly.
_API = {
    'LithoDataset': ('dataset.synthetic', 'LithoDataset'),
    'generate_split': ('dataset.synthetic', 'generate_split'),
    'load_or_generate': ('dataset.synthetic', 'load_or_generate'),
    'CONTRAST_COL': ('dataset.synthetic', 'CONTRAST_COL'),
    'LIBRARY_FAMILIES': ('dataset.targets', 'LIBRARY_FAMILIES'),
    'bowtie_lines': ('dataset.targets', 'bowtie_lines'),
    'library_target': ('dataset.targets', 'library_target'),
    'target_from_upload': ('dataset.targets', 'target_from_upload'),
    'CONDITIONS': ('dataset.challenge', 'CONDITIONS'),
    'NOMINAL': ('dataset.challenge', 'NOMINAL'),
    'SHIFTED': ('dataset.challenge', 'SHIFTED'),
    'TEST_CASES': ('dataset.challenge', 'TEST_CASES'),
    'UNSEEN_CASES': ('dataset.challenge', 'UNSEEN_CASES'),
    'challenge_target': ('dataset.challenge', 'challenge_target'),
    'challenge_targets': ('dataset.challenge', 'challenge_targets'),
    'condition_process': ('dataset.challenge', 'condition_process'),
    'DATA_DIR': ('dataset.config', 'DATA_DIR'),
    'DEFAULT_SPLIT_SIZES': ('dataset.config', 'DEFAULT_SPLIT_SIZES'),
    'RANDOM_SEED': ('dataset.config', 'RANDOM_SEED'),
    'SPLIT_SEED_OFFSET': ('dataset.config', 'SPLIT_SEED_OFFSET'),
    'TRAIN_FAMILIES': ('dataset.config', 'TRAIN_FAMILIES'),
    'UNSEEN_FAMILY': ('dataset.config', 'UNSEEN_FAMILY'),
}
__all__ = list(_API)


def __getattr__(name):
    if name in _API:
        module, attr = _API[name]
        value = getattr(import_module(module), attr)
        globals()[name] = value
        return value
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    return sorted(list(globals()) + __all__)


if TYPE_CHECKING:   # for editors and type checkers
    from dataset.synthetic import LithoDataset, generate_split, load_or_generate, CONTRAST_COL  # noqa: F401
    from dataset.targets import LIBRARY_FAMILIES, bowtie_lines, library_target, target_from_upload  # noqa: F401
    from dataset.challenge import CONDITIONS, NOMINAL, SHIFTED, TEST_CASES, UNSEEN_CASES, challenge_target, challenge_targets, condition_process  # noqa: F401
    from dataset.config import DATA_DIR, DEFAULT_SPLIT_SIZES, RANDOM_SEED, SPLIT_SEED_OFFSET, TRAIN_FAMILIES, UNSEEN_FAMILY  # noqa: F401
