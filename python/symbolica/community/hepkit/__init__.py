"""High-energy physics tools for symbolic and numerical calculations.

Use ``hepkit.Model``, ``hepkit.Process`` and ``hepkit.Kinematics`` as entry points.
Domain modules such as ``hepkit.diagram`` expose generation and routing options.
``hepkit.oneloop`` provides symbolic one-loop reduction, with scalar master
evaluation available in native builds. Exact parametric and Laporta IBP solving
through ``hepkit.IBPFamily`` is available in native and Pyodide builds.
"""

import sys as _sys
from importlib import import_module as _import_module
from types import ModuleType as _ModuleType

from symbolica.community.hepkit_native import *
from symbolica.community.hepkit_native import initialize_module

# FeynKit registers its domains on the native module. Publish the same objects
# under the installed package name for qualified imports and pickling.
for _domain in tuple(globals().values()):
    if isinstance(_domain, _ModuleType) and _domain.__name__.startswith(__name__ + "."):
        _sys.modules[_domain.__name__] = _domain

initialize_module()
del initialize_module, _domain, _sys, _ModuleType

from . import ibp as ibp
# The native module also exports a bare rustred attribute. Resolve the
# convenience package explicitly so both import styles share one module.
rustred = _import_module(".rustred", __name__)
del _import_module

from . import oneloop as oneloop

from . import sector_decomposition as sector_decomposition
from .sector_decomposition import (
    CompilationSettings as CompilationSettings,
    StabilitySettings as StabilitySettings,
    GenerationSession as GenerationSession,
    IntegrationObservation as IntegrationObservation,
    SectorContribution as SectorContribution,
    LiveObservation as LiveObservation,
    LiveSector as LiveSector,
    LiveEstimate as LiveEstimate,
    EvaluatorTiming as EvaluatorTiming,
)
from . import integration as integration
