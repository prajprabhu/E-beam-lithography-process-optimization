"""TwinLitho digital twin: expose -> scatter -> develop.

    from twinlitho import Process, TwinLitho, geometry, metrics, BatchSimulator
    twin = TwinLitho(Process(dx=2, dy=-1)); exposure = twin.forward(dose)

Modules
    sim     reference NumPy model copied from the challenge notebook (Process, TwinLitho, geometry, metrics)
    batch   batched GPU forward model for many dose maps and processes (BatchSimulator)
    v2      the challenge's TwinLitho v2.0 engine (JSON schemas, virtual instrument), verbatim
    export  write a dose map + process in the challenge JSON format     (python -m twinlitho.export)
    config  grid constants (SIZE, PITCH, DOSE_CAP, THRESHOLD), PROCESS_NAMES and project paths
"""
from importlib import import_module
from typing import TYPE_CHECKING

# Public API: name -> (module, attribute). Loaded on first use, so "python -m twinlitho.<module>" runs cleanly.
_API = {
    'Process': ('twinlitho.sim', 'Process'),
    'TwinLitho': ('twinlitho.sim', 'TwinLitho'),
    'geometry': ('twinlitho.sim', 'geometry'),
    'metrics': ('twinlitho.sim', 'metrics'),
    'BatchSimulator': ('twinlitho.batch', 'BatchSimulator'),
    'default_device': ('twinlitho.batch', 'default_device'),
    'export_twinlitho': ('twinlitho.export', 'export_twinlitho'),
    'print_export': ('twinlitho.export', 'print_export'),
    'SIZE': ('twinlitho.config', 'SIZE'),
    'PITCH': ('twinlitho.config', 'PITCH'),
    'DOSE_CAP': ('twinlitho.config', 'DOSE_CAP'),
    'THRESHOLD': ('twinlitho.config', 'THRESHOLD'),
    'PROCESS_NAMES': ('twinlitho.config', 'PROCESS_NAMES'),
    'PROJECT_DIR': ('twinlitho.config', 'PROJECT_DIR'),
    'RESULTS_DIR': ('twinlitho.config', 'RESULTS_DIR'),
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
    from twinlitho.sim import Process, TwinLitho, geometry, metrics  # noqa: F401
    from twinlitho.batch import BatchSimulator, default_device  # noqa: F401
    from twinlitho.export import export_twinlitho, print_export  # noqa: F401
    from twinlitho.config import SIZE, PITCH, DOSE_CAP, THRESHOLD, PROCESS_NAMES, PROJECT_DIR, RESULTS_DIR  # noqa: F401
