from .kernelentry import kernelentry
from .lang import annotate_hint

# HCU tuner compatibility: keep pre-upgrade `triton.utils.*` entry points.
# Implementation lives in `triton.backends.hcu`; these are stable aliases.
try:
    from triton.backends.hcu.autotuner import hcutune  # noqa: F401
    from triton.backends.hcu._utils import get_gpu_label  # noqa: F401
    from triton.backends.hcu.testing import dist_perf_report  # noqa: F401
    from . import hcutuner  # noqa: F401
except ImportError:  # pragma: no cover - non-HCU installs
    hcutune = None  # type: ignore[assignment]
    get_gpu_label = None  # type: ignore[assignment]
    dist_perf_report = None  # type: ignore[assignment]
    hcutuner = None  # type: ignore[assignment]

__all__ = [
    "kernelentry",
    "annotate_hint",
    "hcutune",
    "get_gpu_label",
    "dist_perf_report",
    "hcutuner",
]
