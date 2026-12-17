"""U-Net surrogate of the digital twin: architecture, encoding, training, evaluation, BO surrogate.

    from unet import load_unet, UNetDevelopModel, RobustIoUObjective
    model, ckpt = load_unet()                     # code/unet/checkpoints/unet_best.pth
    objective = RobustIoUObjective(UNetDevelopModel(model, ckpt), target, offsets)

Modules
    model      U-Net (10 channels in, 1 out) and the (dose, process) wrapper; load_unet
    encoding   differentiable dose -> viridis RGB, process channels
    metrics    BCE loss on soft targets, soft IoU, hard IoU and Dice
    surrogate  U-Net and physics development models; robust soft-IoU objective (mu, sigma, gradients)
    train      training with best-validation checkpointing      (python -m unet.train)
    evaluate   test / unseen-family evaluation and figures       (python -m unet.evaluate)
    plotting   training and evaluation figures
    config     encoding constants, checkpoint and result paths
Folders: checkpoints/ (weights), data/ (cached synthetic splits), results/ (training and evaluation outputs).
"""
from importlib import import_module
from typing import TYPE_CHECKING

# Public API: name -> (module, attribute). Loaded on first use, so "python -m unet.<module>" runs cleanly.
_API = {
    'UNet': ('unet.model', 'UNet'),
    'DoseProcessUNet': ('unet.model', 'DoseProcessUNet'),
    'load_unet': ('unet.model', 'load_unet'),
    'dose_to_rgb': ('unet.encoding', 'dose_to_rgb'),
    'dose_to_rgb_numpy': ('unet.encoding', 'dose_to_rgb_numpy'),
    'exposure_to_rgb_numpy': ('unet.encoding', 'exposure_to_rgb_numpy'),
    'make_unet_input': ('unet.encoding', 'make_unet_input'),
    'encoding_spec': ('unet.encoding', 'encoding_spec'),
    'BCEDiceLoss': ('unet.metrics', 'BCEDiceLoss'),
    'soft_iou': ('unet.metrics', 'soft_iou'),
    'iou_dice': ('unet.metrics', 'iou_dice'),
    'soft_iou_against_target': ('unet.metrics', 'soft_iou_against_target'),
    'UNetDevelopModel': ('unet.surrogate', 'UNetDevelopModel'),
    'PhysicsDevelopModel': ('unet.surrogate', 'PhysicsDevelopModel'),
    'RobustIoUObjective': ('unet.surrogate', 'RobustIoUObjective'),
    'CHECKPOINT_DIR': ('unet.config', 'CHECKPOINT_DIR'),
    'DEFAULT_CHECKPOINT': ('unet.config', 'DEFAULT_CHECKPOINT'),
    'UNET_RESULTS_DIR': ('unet.config', 'UNET_RESULTS_DIR'),
    'UNET_IN_CHANNELS': ('unet.config', 'UNET_IN_CHANNELS'),
    'UNET_OUT_CHANNELS': ('unet.config', 'UNET_OUT_CHANNELS'),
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
    from unet.model import UNet, DoseProcessUNet, load_unet  # noqa: F401
    from unet.encoding import dose_to_rgb, dose_to_rgb_numpy, exposure_to_rgb_numpy, make_unet_input, encoding_spec  # noqa: F401
    from unet.metrics import BCEDiceLoss, soft_iou, iou_dice, soft_iou_against_target  # noqa: F401
    from unet.surrogate import UNetDevelopModel, PhysicsDevelopModel, RobustIoUObjective  # noqa: F401
    from unet.config import CHECKPOINT_DIR, DEFAULT_CHECKPOINT, UNET_RESULTS_DIR, UNET_IN_CHANNELS, UNET_OUT_CHANNELS  # noqa: F401
