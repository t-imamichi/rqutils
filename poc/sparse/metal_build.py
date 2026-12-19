"""Builds ``metal_ffi/metal_ffi.mm`` into a library, for ``metal_ffi.py`` and ``metal_pairs.py``.

Compiled with the Xcode command-line tools' ``clang++`` into the temp directory, keyed by a hash of the
source and jaxlib's FFI headers' location, so a new revision rebuilds and an old one is reused.
"""

import ctypes
import hashlib
import os
import subprocess
import tempfile

import jax

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metal_ffi", "metal_ffi.mm")


def build():
    """The handler library's path, compiled once per source revision."""
    include = jax.ffi.include_dir()
    with open(SOURCE, "rb") as f:
        key = hashlib.sha256(f.read() + include.encode()).hexdigest()[:16]
    lib = os.path.join(tempfile.gettempdir(), "rqutils-metal-ffi", f"libmetal_ffi-{key}.dylib")
    if not os.path.exists(lib):
        os.makedirs(os.path.dirname(lib), exist_ok=True)
        cmd = ["xcrun", "clang++", "-std=c++17", "-O2", "-fobjc-arc", "-shared", f"-I{include}"]
        cmd += ["-framework", "Metal", "-framework", "Foundation", "-o", lib, SOURCE]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"build failed:\n{result.stderr}")
    return lib


LIB = ctypes.cdll.LoadLibrary(build())
