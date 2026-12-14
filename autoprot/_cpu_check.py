"""Warn about CPU features required by the default Polars runtime."""

import platform
import sys
import warnings

# Linux calls the LZCNT feature "abm" on some processors.
_REQUIRED_FLAGS = {
    "avx": {"avx"},
    "avx2": {"avx2"},
    "fma": {"fma"},
    "bmi1": {"bmi1"},
    "bmi2": {"bmi2"},
    "lzcnt": {"lzcnt", "abm"},
    "pclmulqdq": {"pclmulqdq"},
    "movbe": {"movbe"},
}


def warn_if_missing_cpu_features():
    """Warn on Linux x86-64 if the default Polars runtime may be unsafe."""
    if sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        return

    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            flag_sets = [
                set(line.partition(":")[2].split())
                for line in cpuinfo
                if line.partition(":")[0].strip() == "flags"
            ]
    except OSError:
        return

    if not flag_sets:
        return
    flags = set.intersection(*flag_sets)
    missing = [name for name, aliases in _REQUIRED_FLAGS.items() if not flags & aliases]
    if missing:
        warnings.warn(
            "This CPU is missing features required by the default Polars runtime: "
            f"{', '.join(missing)}. Importing that runtime may terminate the Python "
            "process with an illegal instruction (signal 4). If using Polars, "
            'add "polars[rtcompat]" to [project].dependencies in pyproject.toml '
            "and reinstall the environment to use the compatible runtime.",
            RuntimeWarning,
            stacklevel=2,
        )
