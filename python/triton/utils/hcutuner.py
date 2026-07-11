"""Compatibility shim: historical `triton.utils.hcutuner` API.

Re-exports HCU autotuner helpers so callers can keep using:
  from triton.utils.hcutuner import get_gpu_label
"""

from triton.backends.hcu.autotuner import *  # noqa: F401,F403
from triton.backends.hcu._utils import (  # noqa: F401
    get_cache_dir,
    get_dump_dir,
    get_gpu_label,
    get_override_dir,
    get_triton_label,
    get_weak_fn_hash,
    triton_version_float,
)
