"""Bayesian optimisation of a dose map (and process) with the U-Net surrogate.

    from bo import ImageBO, ProcessSpace, process_variation_offsets
    bo = ImageBO(target, ProcessSpace(), unet_objective, physics_objective); bo.run()

Modules
    design_space         process bounds and tolerances, dose-map generator, ProcessSpace
    bayes_opt            Expected Improvement and the image BO loop with gradient refinement (ImageBO)
    run_bo               command-line BO run with digital-twin verification   (python -m bo.run_bo)
    run_bo.ipynb         one BO run per geometry family, 1 nm-gap bowtie cases, JSON export
    app                  interactive BO dashboard                              (python -m bo.app)
    challenge_benchmark  U-Net accuracy and BO on the challenge test conditions (python -m bo.challenge_benchmark)
    plotting             BO figures
    config               BO defaults
"""
from importlib import import_module
from typing import TYPE_CHECKING

# Public API: name -> (module, attribute). Loaded on first use, so "python -m bo.<module>" runs cleanly.
_API = {
    'ImageBO': ('bo.bayes_opt', 'ImageBO'),
    'BOHistory': ('bo.bayes_opt', 'BOHistory'),
    'expected_improvement': ('bo.bayes_opt', 'expected_improvement'),
    'expected_improvement_torch': ('bo.bayes_opt', 'expected_improvement_torch'),
    'ParamSpec': ('bo.design_space', 'ParamSpec'),
    'ProcessSpace': ('bo.design_space', 'ProcessSpace'),
    'PROCESS_SPECS': ('bo.design_space', 'PROCESS_SPECS'),
    'NOMINAL_PROCESS': ('bo.design_space', 'NOMINAL_PROCESS'),
    'NOMINAL_DOSE': ('bo.design_space', 'NOMINAL_DOSE'),
    'process_dict': ('bo.design_space', 'process_dict'),
    'clip_process': ('bo.design_space', 'clip_process'),
    'sample_process': ('bo.design_space', 'sample_process'),
    'process_variation_offsets': ('bo.design_space', 'process_variation_offsets'),
    'random_dose_map': ('bo.design_space', 'random_dose_map'),
    'sample_generator': ('bo.design_space', 'sample_generator'),
    'N_PROCESS_SAMPLES': ('bo.config', 'N_PROCESS_SAMPLES'),
    'BO_N_INIT': ('bo.config', 'BO_N_INIT'),
    'BO_N_ITER': ('bo.config', 'BO_N_ITER'),
    'BO_N_CANDIDATES': ('bo.config', 'BO_N_CANDIDATES'),
    'BO_N_REFINE': ('bo.config', 'BO_N_REFINE'),
    'BO_REFINE_STEPS': ('bo.config', 'BO_REFINE_STEPS'),
    'BO_REFINE_LR': ('bo.config', 'BO_REFINE_LR'),
    'BO_LOCAL_DOSE_SIGMA': ('bo.config', 'BO_LOCAL_DOSE_SIGMA'),
    'BO_LOCAL_PROCESS_SIGMA': ('bo.config', 'BO_LOCAL_PROCESS_SIGMA'),
    'BO_XI': ('bo.config', 'BO_XI'),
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
    from bo.bayes_opt import ImageBO, BOHistory, expected_improvement, expected_improvement_torch  # noqa: F401
    from bo.design_space import ParamSpec, ProcessSpace, PROCESS_SPECS, NOMINAL_PROCESS, NOMINAL_DOSE, process_dict, clip_process, sample_process, process_variation_offsets, random_dose_map, sample_generator  # noqa: F401
    from bo.config import N_PROCESS_SAMPLES, BO_N_INIT, BO_N_ITER, BO_N_CANDIDATES, BO_N_REFINE, BO_REFINE_STEPS, BO_REFINE_LR, BO_LOCAL_DOSE_SIGMA, BO_LOCAL_PROCESS_SIGMA, BO_XI  # noqa: F401
