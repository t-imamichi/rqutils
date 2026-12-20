"""Builds a ``jax.ffi`` handler library from one source file, for ``metal_build.py`` and ``cpu_pairs.py``.

Compiled with ``clang++`` (the Xcode command-line tools' on macOS) into the temp directory, keyed by a hash of
the source, the flags, and jaxlib's version and FFI headers' location, so a new revision rebuilds and an old one is reused.
"""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

import jax
import jaxlib


def build(source, flags=()):
    """The library's path for ``source``, compiled with ``flags`` once per source revision."""
    include = jax.ffi.include_dir()
    with open(source, "rb") as f:
        tag = f"{include} {jaxlib.__version__} {' '.join(flags)}"
        key = hashlib.sha256(f.read() + tag.encode()).hexdigest()[:16]
    name = os.path.splitext(os.path.basename(source))[0]
    lib = os.path.join(tempfile.gettempdir(), "rqutils-ffi", f"lib{name}-{key}.so")
    if not os.path.exists(lib):
        os.makedirs(os.path.dirname(lib), exist_ok=True)
        compiler = (
            ["xcrun", "clang++"] if sys.platform == "darwin" else [shutil.which("clang++") or "g++"]
        )
        cmd = [
            *compiler,
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{include}",
            *flags,
            "-o",
            lib,
            source,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"build failed:\n{result.stderr}")
    return lib
