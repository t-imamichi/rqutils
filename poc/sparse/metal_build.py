"""Builds and loads ``metal_ffi/metal_ffi.mm``, for ``metal_ffi.py`` and ``metal_pairs.py`` (``ffi_build.py``)."""

import ctypes
import os

from ffi_build import build

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metal_ffi", "metal_ffi.mm")
FLAGS = ("-O2", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation")
LIB = ctypes.cdll.LoadLibrary(build(SOURCE, FLAGS))
