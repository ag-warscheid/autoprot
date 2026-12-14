"""Tests for the CPU feature warning without importing native dependencies."""

import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import warnings

import pytest


@pytest.fixture
def cpu_check(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "autoprot" / "_cpu_check.py"
    spec = importlib.util.spec_from_file_location("autoprot_cpu_check_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(module, "platform", SimpleNamespace(machine=lambda: "x86_64"))
    return module


def set_cpuinfo(monkeypatch, cpu_check, text):
    monkeypatch.setattr(
        cpu_check, "open", lambda *args, **kwargs: io.StringIO(text), raising=False
    )


def test_warns_about_missing_features_and_polars_compat(cpu_check, monkeypatch):
    set_cpuinfo(monkeypatch, cpu_check, "processor : 0\nflags : sse2 sse4_2\n")
    with pytest.warns(RuntimeWarning, match="polars\\[rtcompat\\]") as caught:
        cpu_check.warn_if_missing_cpu_features()
    message = str(caught[0].message)
    assert "avx, avx2, fma, bmi1, bmi2, lzcnt, pclmulqdq, movbe" in message
    assert "signal 4" in message
    assert "[project].dependencies" in message
    assert "pyproject.toml" in message


def test_complete_flags_with_linux_lzcnt_alias_do_not_warn(cpu_check, monkeypatch):
    set_cpuinfo(
        monkeypatch,
        cpu_check,
        "flags : avx avx2 fma bmi1 bmi2 abm pclmulqdq movbe\n",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cpu_check.warn_if_missing_cpu_features()


def test_checks_all_reported_cpus(cpu_check, monkeypatch):
    set_cpuinfo(
        monkeypatch,
        cpu_check,
        "flags : avx avx2 fma bmi1 bmi2 lzcnt pclmulqdq movbe\n"
        "flags : avx fma bmi1 bmi2 lzcnt pclmulqdq movbe\n",
    )
    with pytest.warns(RuntimeWarning, match="avx2"):
        cpu_check.warn_if_missing_cpu_features()


@pytest.mark.parametrize(
    "platform_name, machine", [("darwin", "x86_64"), ("linux", "aarch64")]
)
def test_other_platforms_are_skipped(cpu_check, monkeypatch, platform_name, machine):
    monkeypatch.setattr(cpu_check, "sys", SimpleNamespace(platform=platform_name))
    monkeypatch.setattr(cpu_check, "platform", SimpleNamespace(machine=lambda: machine))

    def fail_to_open(*args, **kwargs):
        raise AssertionError("should not read Linux x86 CPU flags")

    monkeypatch.setattr(cpu_check, "open", fail_to_open, raising=False)
    cpu_check.warn_if_missing_cpu_features()


def test_unavailable_or_empty_cpuinfo_is_skipped(cpu_check, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("unavailable")

    monkeypatch.setattr(cpu_check, "open", unavailable, raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cpu_check.warn_if_missing_cpu_features()
        set_cpuinfo(monkeypatch, cpu_check, "processor : 0\n")
        cpu_check.warn_if_missing_cpu_features()
