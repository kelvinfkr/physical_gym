# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Choose XLA options before the command imports JAX."""
import os
import shlex
import subprocess
import sys

DEFAULTS = ["--xla_gpu_deterministic_ops=true", "--xla_gpu_autotune_level=0",
            "--xla_gpu_enable_command_buffer=-DYNAMIC_SLICE_FUSION"]


def row_flags(training):
    flags = training.get("xla_flags") or []
    if isinstance(flags, str):
        flags = [flags]
    return list(dict.fromkeys(f for group in flags for f in shlex.split(group))) or DEFAULTS


def _accepted(flags):
    # XLA can abort the process on an unknown flag or value. Let the installed
    # build parse the flags in a child without reserving any GPU memory.
    env = dict(os.environ, XLA_FLAGS=" ".join(flags), JAX_PLATFORMS="cpu", JAX_PLATFORM_NAME="cpu")
    probe = """import os
if os.name == 'posix':
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
import jax
jax.jit(lambda: 0).lower().compile()
"""
    return subprocess.run([sys.executable, "-c", probe], env=env, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def configure(training):
    """Keep XLA_FLAGS untested. User option names override proposed additions.

    Split row options with shlex and deduplicate exact tokens in order. Use
    DEFAULTS if empty. Names are the part before '='. Prepend accepted additions.
    Use the first nonempty platform variable (JAX_PLATFORMS, JAX_PLATFORM_NAME).
    A gpu, cuda or rocm entry allows --xla_gpu_ additions. Without a platform,
    allow them unless CUDA_VISIBLE_DEVICES is empty or -1. This is a heuristic,
    even when all three variables are unset. Probe only additions on CPU, first
    together, then cumulatively in order if the group failed.
    """
    user = os.environ.get("XLA_FLAGS", "")
    names = {f.partition("=")[0] for f in shlex.split(user)}
    platforms = os.environ.get("JAX_PLATFORMS") or os.environ.get("JAX_PLATFORM_NAME", "")
    if platforms:
        gpu = any(p.strip().lower() in ("gpu", "cuda", "rocm") for p in platforms.split(","))
    else:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1")
    extra = [f for f in row_flags(training) if f.partition("=")[0] not in names
             and (gpu or not f.startswith("--xla_gpu_"))]
    if extra and not _accepted(extra):
        good = []
        for flag in extra:
            if _accepted([*good, flag]):
                good.append(flag)
            else:
                print(f"XLA could not use {flag}. Skipping it.", file=sys.stderr)
        extra = good
    os.environ["XLA_FLAGS"] = " ".join([*extra, user]).strip() if extra else user
