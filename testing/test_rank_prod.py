# -*- coding: utf-8 -*-
"""Tests for ``autoprot.analysis.stat_test.rank_prod``.

The Python backend (``backend='py'``) is compared against the R RankProd
package (``backend='r'``) for the deterministic one-sample case. The R side
is invoked for real — no mocking of the R call — via the shipped
``autoprot/RFunctions.R`` and the local Rscript. R-backed tests are skipped
whenever R with RankProd is not available, so test discovery works without R.
``autoprot.set_r_path`` is deliberately not used: it would run the R preflight
installation and write ``R_environment.csv`` into the working directory.
Instead, ``r_helper.return_r_path`` (the single call the R backend makes) is
monkeypatched to return the real R paths, and the current working directory is
moved to ``tmp_path`` so the intermediary CSV files land in a throwaway
directory.

Two-class analyses use different random number generators for pairing
replicates in Python and R, so two-sample tests only check statistical
sanity, not numeric parity.
"""

import functools
import os
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

import autoprot.analysis as ana
from autoprot import r_helper

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RFUNCTIONS = os.path.join(REPO_ROOT, "autoprot", "RFunctions.R")
PIXI_RSCRIPT = os.path.join(REPO_ROOT, ".pixi", "envs", "default", "bin", "Rscript")


def _find_rscript():
    env_r = os.environ.get("AUTOPROT_R")
    if env_r:
        return env_r
    if os.path.isfile(PIXI_RSCRIPT):
        return PIXI_RSCRIPT
    return shutil.which("Rscript")


RSCRIPT = _find_rscript()


@functools.lru_cache(maxsize=1)
def have_r():
    """True when Rscript can load the RankProd package (probed once)."""
    if not RSCRIPT or not os.path.isfile(RSCRIPT):
        return False
    try:
        proc = subprocess.run(
            [
                RSCRIPT,
                "-e",
                "quit(status = !requireNamespace('RankProd', quietly = TRUE))",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=300,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


STAT_COLS = {"product": "RP", "sum": "RS"}
P_VALUE_COLS = (
    "PValue_class1<class2",
    "PValue_class1>class2",
    "adj.P.Val_class1<class2",
    "adj.P.Val_class1>class2",
)


def expected_rankprod_cols(method, cond=""):
    return [STAT_COLS[method] + cond, "logFC" + cond] + [c + cond for c in P_VALUE_COLS]


@pytest.fixture(autouse=True)
def _tmp_cwd(monkeypatch, tmp_path):
    """Keep the R intermediary files out of the repository."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture()
def local_r(monkeypatch):
    if not have_r():
        pytest.skip("R with the RankProd package is not available")
    # bypass the R installation preflight (and its R_environment.csv write) by
    # pinning exactly the paths the R backend needs
    monkeypatch.setattr(r_helper, "return_r_path", lambda: (RFUNCTIONS, RSCRIPT))


@pytest.fixture()
def one_sample_df():
    rng = np.random.default_rng(11)
    return pd.DataFrame(
        {
            "r1": rng.normal(0.5, 1.0, 20),
            "r2": rng.normal(0.5, 1.0, 20),
            "r3": rng.normal(0.5, 1.0, 20),
            "r4": rng.normal(0.5, 1.0, 20),
        }
    )


@pytest.fixture()
def missing_ties_df(one_sample_df):
    df = one_sample_df.copy()
    df.loc[0, "r1"] = np.nan
    df.loc[5, "r2"] = np.nan
    df.loc[6, ["r3", "r4"]] = np.nan
    # one completely missing row: excluded from testing, NaN in the output
    df.loc[7, ["r1", "r2", "r3", "r4"]] = np.nan
    # deliberate ties; RankProd breaks ties in input order, never averages
    df.loc[1, "r2"] = df.loc[2, "r2"]
    df.loc[3, "r3"] = df.loc[4, "r3"]
    return df


@pytest.fixture()
def ties_df():
    # integer-valued data -> many ties in every replicate
    return pd.DataFrame(
        {
            "r1": [1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 6, 7],
            "r2": [2, 1, 3, 3, 4, 3, 4, 5, 5, 6, 7, 7],
            "r3": [1, 2, 3, 2, 4, 5, 4, 4, 6, 6, 7, 7],
        }
    )


@pytest.fixture()
def two_sample_df():
    # generic (complete) two-sample data; note a uniform group shift leaves
    # all per-row fold-change ranks unchanged, so no test asserts power on it
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "a1": rng.normal(0.0, 1.0, 30),
            "a2": rng.normal(0.0, 1.0, 30),
            "a3": rng.normal(0.0, 1.0, 30),
            "b1": rng.normal(1.5, 1.0, 30),
            "b2": rng.normal(1.5, 1.0, 30),
            "b3": rng.normal(1.5, 1.0, 30),
        }
    )


# ---------------------------------------------------------------------------
# structure / API (no R required)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method,stat", [("product", "RP"), ("sum", "RS")])
def test_one_sample_output_structure(one_sample_df, method, stat):
    res = ana.rank_prod(
        one_sample_df, ["r1", "r2", "r3", "r4"], cond="_x", backend="py", method=method
    )
    expected = list(one_sample_df.columns) + expected_rankprod_cols(method, "_x")
    assert list(res.columns) == expected
    assert res.shape == (one_sample_df.shape[0], len(expected))
    assert f"{stat}_x" in res.columns
    assert "UID" not in res.columns
    assert res.index.equals(one_sample_df.index)


@pytest.mark.parametrize("method", ["product", "sum"])
def test_one_sample_backend_case_insensitive(one_sample_df, method):
    res = ana.rank_prod(
        one_sample_df, ["r1", "r2", "r3", "r4"], backend="PY", method=method.upper()
    )
    assert STAT_COLS[method] in res.columns


@pytest.mark.parametrize("method,stat", [("product", "RP"), ("sum", "RS")])
def test_return_cols_with_suffix(one_sample_df, method, stat):
    res, cols = ana.rank_prod(
        one_sample_df,
        ["r1", "r2", "r3", "r4"],
        cond="_s",
        backend="py",
        method=method,
        return_cols=True,
    )
    assert isinstance(res, pd.DataFrame)
    assert cols == expected_rankprod_cols(method, "_s")
    assert all(c in res.columns for c in cols)
    assert "UID" not in cols


@pytest.mark.parametrize("method", ["product", "sum"])
def test_return_cols_without_suffix(one_sample_df, method):
    res, cols = ana.rank_prod(
        one_sample_df,
        ["r1", "r2", "r3", "r4"],
        backend="py",
        method=method,
        return_cols=True,
    )
    assert cols == expected_rankprod_cols(method)


def test_nested_single_group_reps_unwrap_to_one_sample(one_sample_df):
    res = ana.rank_prod(one_sample_df, [["r1", "r2", "r3"]], backend="py")
    assert "RP" in res.columns
    assert "UID" not in res.columns


def test_default_method_is_product(one_sample_df):
    res = ana.rank_prod(one_sample_df, ["r1", "r2", "r3", "r4"], backend="py")
    assert "RP" in res.columns


def test_print_r_warns_on_py_backend(one_sample_df):
    with pytest.warns(UserWarning, match="print_r"):
        ana.rank_prod(
            one_sample_df, ["r1", "r2", "r3", "r4"], backend="py", print_r=True
        )


def test_py_backend_does_not_touch_r(monkeypatch, one_sample_df):
    def _boom(*args, **kwargs):
        raise AssertionError("backend='py' must not consult R")

    monkeypatch.setattr(r_helper, "return_r_path", _boom)
    monkeypatch.setattr(r_helper, "run_r_command", _boom)
    res = ana.rank_prod(one_sample_df, ["r1", "r2", "r3", "r4"], backend="py")
    assert "RP" in res.columns


def test_default_backend_dispatches_to_r(monkeypatch, one_sample_df):
    sentinel = RuntimeError("sentinel: the R backend was reached")

    def _boom():
        raise sentinel

    monkeypatch.setattr(r_helper, "return_r_path", _boom)
    with pytest.raises(RuntimeError, match="sentinel"):
        ana.rank_prod(one_sample_df, ["r1", "r2", "r3", "r4"])


def test_invalid_backend_raises_before_r_is_used(monkeypatch, one_sample_df):
    def _boom(*args, **kwargs):
        raise AssertionError("invalid backend must be rejected before R is used")

    monkeypatch.setattr(r_helper, "return_r_path", _boom)
    with pytest.raises(ValueError, match="backend"):
        ana.rank_prod(one_sample_df, ["r1", "r2"], backend="python")


# ---------------------------------------------------------------------------
# one-sample vs R: deterministic, should match closely
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method,stat", [("product", "RP"), ("sum", "RS")])
@pytest.mark.parametrize("correct_fc", [True, False])
def test_one_sample_matches_r_complete(
    one_sample_df, method, stat, correct_fc, local_r
):
    reps = ["r1", "r2", "r3", "r4"]
    py_res = ana.rank_prod(
        one_sample_df,
        reps,
        backend="py",
        method=method,
        correct_fc=correct_fc,
        cond="_t",
    )
    r_res = ana.rank_prod(
        one_sample_df,
        reps,
        backend="r",
        method=method,
        correct_fc=correct_fc,
        cond="_t",
    )
    assert list(r_res.columns) == list(one_sample_df.columns) + expected_rankprod_cols(
        method, "_t"
    )
    for col in expected_rankprod_cols(method, "_t"):
        np.testing.assert_allclose(
            py_res[col].to_numpy(dtype=float),
            r_res[col].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
        )


@pytest.mark.parametrize("method,stat", [("product", "RP"), ("sum", "RS")])
@pytest.mark.parametrize("correct_fc", [True, False])
def test_one_sample_matches_r_missing_and_ties(
    missing_ties_df, method, stat, correct_fc, local_r
):
    reps = ["r1", "r2", "r3", "r4"]
    py_res = ana.rank_prod(
        missing_ties_df,
        reps,
        backend="py",
        method=method,
        correct_fc=correct_fc,
        cond="_t",
    )
    r_res = ana.rank_prod(
        missing_ties_df,
        reps,
        backend="r",
        method=method,
        correct_fc=correct_fc,
        cond="_t",
    )
    for col in expected_rankprod_cols(method, "_t"):
        np.testing.assert_allclose(
            py_res[col].to_numpy(dtype=float),
            r_res[col].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
        )


@pytest.mark.parametrize("method,stat", [("product", "RP"), ("sum", "RS")])
def test_one_sample_matches_r_integer_ties(ties_df, method, stat, local_r):
    reps = ["r1", "r2", "r3"]
    py_res = ana.rank_prod(ties_df, reps, backend="py", method=method, cond="_t")
    r_res = ana.rank_prod(ties_df, reps, backend="r", method=method, cond="_t")
    for col in expected_rankprod_cols(method, "_t"):
        np.testing.assert_allclose(
            py_res[col].to_numpy(dtype=float),
            r_res[col].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
        )


def test_r_backend_return_cols_and_no_stray_files(one_sample_df, local_r, tmp_path):
    res, cols = ana.rank_prod(
        one_sample_df,
        ["r1", "r2", "r3", "r4"],
        cond="_y",
        backend="r",
        return_cols=True,
    )
    assert cols == expected_rankprod_cols("product", "_y")
    assert "UID" not in res.columns
    # the R input/output CSVs and R_environment.csv must not be left behind
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# correct_fc
# ---------------------------------------------------------------------------


def test_correct_fc_true_recomputes_row_means(missing_ties_df):
    res = ana.rank_prod(
        missing_ties_df,
        ["r1", "r2", "r3", "r4"],
        backend="py",
        correct_fc=True,
        cond="_c",
    )
    expected = missing_ties_df[["r1", "r2", "r3", "r4"]].mean(axis=1, skipna=True)
    np.testing.assert_allclose(res["logFC_c"], expected, rtol=1e-12, atol=1e-12)


def test_correct_fc_false_keeps_rankprod_fold_changes(missing_ties_df):
    res = ana.rank_prod(
        missing_ties_df,
        ["r1", "r2", "r3", "r4"],
        backend="py",
        correct_fc=False,
        cond="_c",
    )
    # rows with any missing value keep the missing fold change
    nan_rows = [0, 5, 6, 7]
    assert res.loc[nan_rows, "logFC_c"].isna().all()
    complete = missing_ties_df.dropna().index
    np.testing.assert_allclose(
        res.loc[complete, "logFC_c"],
        missing_ties_df.loc[complete].mean(axis=1),
        rtol=1e-12,
        atol=1e-12,
    )


def test_correct_fc_two_sample_recomputes_group_difference(two_sample_df):
    reps = [["a1", "a2", "a3"], ["b1", "b2", "b3"]]
    res = ana.rank_prod(two_sample_df, reps, backend="py", correct_fc=True)
    expected = two_sample_df[["a1", "a2", "a3"]].mean(axis=1) - two_sample_df[
        ["b1", "b2", "b3"]
    ].mean(axis=1)
    np.testing.assert_allclose(res["logFC"], expected, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# min_vv filtering / indices / input handling
# ---------------------------------------------------------------------------


def test_min_vv_filters_rows_one_sample():
    df = pd.DataFrame(
        {
            "r1": [1.0, np.nan, 3.0],
            "r2": [2.0, np.nan, 4.0],
            "r3": [np.nan, np.nan, 5.0],
        }
    )
    res = ana.rank_prod(df, ["r1", "r2", "r3"], backend="py", min_vv=2)
    assert np.isfinite(res["RP"].iloc[0])
    assert pd.isna(res["RP"].iloc[1])
    assert np.isfinite(res["RP"].iloc[2])


def test_min_vv_filters_rows_two_sample():
    df = pd.DataFrame(
        {
            "a1": [1.0, 2.0, 3.0],
            "a2": [2.0, 3.0, 4.0],
            "b1": [0.0, 1.0, 2.0],
            "b2": [1.0, np.nan, 3.0],
        },
        index=[9, 4, 7],
    )
    before = df.copy(deep=True)
    res = ana.rank_prod(df, [["a1", "a2"], ["b1", "b2"]], backend="py", min_vv=2)
    pd.testing.assert_frame_equal(df, before)
    assert list(res.index) == [9, 4, 7]
    assert pd.isna(res.loc[4, "RP"])  # second group has only one valid value
    assert res.loc[[9, 7], "RP"].notna().all()


def test_custom_index_preserved(one_sample_df):
    df = one_sample_df.copy()
    df.index = [f"gene_{i}" for i in range(len(df))]
    res = ana.rank_prod(df, ["r1", "r2", "r3"], backend="py")
    assert list(res.index) == list(df.index)


def test_input_dataframe_not_mutated(one_sample_df, two_sample_df):
    one_snapshot = one_sample_df.copy(deep=True)
    ana.rank_prod(one_sample_df, ["r1", "r2", "r3", "r4"], backend="py")
    pd.testing.assert_frame_equal(one_sample_df, one_snapshot)
    two_snapshot = two_sample_df.copy(deep=True)
    ana.rank_prod(two_sample_df, [["a1", "a2", "a3"], ["b1", "b2", "b3"]], backend="py")
    pd.testing.assert_frame_equal(two_sample_df, two_snapshot)


@pytest.mark.parametrize(
    "bad", [0, -1, 1.5, "2", True, np.int64(0), np.bool_(True), None]
)
def test_invalid_min_vv_rejected(one_sample_df, bad):
    with pytest.raises(ValueError, match="min_vv"):
        ana.rank_prod(one_sample_df, ["r1", "r2"], backend="py", min_vv=bad)


# ---------------------------------------------------------------------------
# invalid inputs
# ---------------------------------------------------------------------------


def test_empty_reps_rejected(one_sample_df):
    with pytest.raises(ValueError, match="at least one replicate"):
        ana.rank_prod(one_sample_df, [], backend="py")


def test_empty_group_rejected(one_sample_df):
    with pytest.raises(ValueError, match="at least one replicate"):
        ana.rank_prod(one_sample_df, [[], ["r1"]], backend="py")


def test_more_than_two_groups_rejected(one_sample_df):
    with pytest.raises(ValueError, match="two sample"):
        ana.rank_prod(one_sample_df, [["r1"], ["r2"], ["r3"]], backend="py")


def test_invalid_method_rejected(one_sample_df):
    with pytest.raises(ValueError, match="method"):
        ana.rank_prod(one_sample_df, ["r1", "r2"], backend="py", method="median")


# ---------------------------------------------------------------------------
# two-sample: statistical sanity only (Python and R pair replicates with
# different RNGs, so numeric parity cannot be asserted)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method,stat", [("product", "RP"), ("sum", "RS")])
def test_two_sample_structure_and_bounds(two_sample_df, method, stat):
    reps = [["a1", "a2", "a3"], ["b1", "b2", "b3"]]
    res = ana.rank_prod(two_sample_df, reps, backend="py", method=method, cond="_x")
    expected = list(two_sample_df.columns) + expected_rankprod_cols(method, "_x")
    assert list(res.columns) == expected
    assert "UID" not in res.columns
    assert res.index.equals(two_sample_df.index)
    # the statistic is a mean of ranks, so it is bounded by [1, n_rows]
    assert ((res[stat + "_x"] >= 1) & (res[stat + "_x"] <= len(two_sample_df))).all()
    for col in [c + "_x" for c in P_VALUE_COLS]:
        assert np.isfinite(res[col]).all()
    for col in ["PValue_class1<class2_x", "PValue_class1>class2_x"]:
        assert res[col].between(0.0, 1.0).all()
    # RankProd PFPs are not capped at 1
    for col in ["adj.P.Val_class1<class2_x", "adj.P.Val_class1>class2_x"]:
        assert (res[col] >= 0.0).all()


@pytest.fixture()
def outlier_two_sample_df():
    # rank-based tests detect genes that change *relative to other genes*, so
    # a uniform shift of one group against the other leaves all ranks
    # unchanged; instead, make a few genes strongly differential
    rng = np.random.default_rng(7)
    a = {name: rng.normal(0.0, 1.0, 50) for name in ["a1", "a2", "a3"]}
    df = pd.DataFrame(
        {
            **a,
            **{
                f"b{i}": v + rng.normal(0.0, 0.3, 50)
                for i, v in enumerate(a.values(), 1)
            },
        }
    )
    outlier_rows = [3, 11, 27, 42]
    for row in outlier_rows:
        df.loc[row, ["b1", "b2", "b3"]] = (
            df.loc[row, ["a1", "a2", "a3"]].to_numpy() + 4.0
        )
    return df, outlier_rows


@pytest.mark.parametrize("method", ["product", "sum"])
def test_two_sample_detects_outlying_genes(outlier_two_sample_df, method):
    df, outlier_rows = outlier_two_sample_df
    reps = [["a1", "a2", "a3"], ["b1", "b2", "b3"]]
    res = ana.rank_prod(df, reps, backend="py", method=method)
    p = res["PValue_class1<class2"]
    # the four strongly differential genes must have tiny p-values
    assert (p.iloc[outlier_rows] < 0.05).all()
    # and be the most significant rows in the data
    assert p.iloc[outlier_rows].max() < p.drop(index=outlier_rows).min()


def test_two_sample_deterministic_across_calls(two_sample_df):
    reps = [["a1", "a2", "a3"], ["b1", "b2", "b3"]]
    res1 = ana.rank_prod(two_sample_df, reps, backend="py", method="product")
    res2 = ana.rank_prod(two_sample_df, reps, backend="py", method="product")
    pd.testing.assert_frame_equal(res1, res2)


def test_two_sample_logfc_sign(two_sample_df):
    reps = [["a1", "a2", "a3"], ["b1", "b2", "b3"]]
    res = ana.rank_prod(two_sample_df, reps, backend="py", method="product")
    expected = two_sample_df[["a1", "a2", "a3"]].mean(axis=1) - two_sample_df[
        ["b1", "b2", "b3"]
    ].mean(axis=1)
    assert np.allclose(res["logFC"], expected)


def test_two_sample_nrep1_is_deterministic():
    # one replicate per group: no random pairing is possible, and the
    # R wrapper cannot process a single observation per class either
    df = pd.DataFrame(
        {
            "a": [1.0, 3.0, 2.0, 5.0, 4.0, 8.0, 7.0, 6.0, 2.5, 9.0],
            "b": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.5, 7.5, 3.5, 10.0],
        }
    )
    res = ana.rank_prod(df, [["a"], ["b"]], backend="py", method="product")
    assert list(res.columns) == ["a", "b"] + expected_rankprod_cols("product")
    assert "UID" not in res.columns
    assert res.index.equals(df.index)
    np.testing.assert_allclose(res["logFC"], df["a"] - df["b"], rtol=1e-12)
    assert np.isfinite(res[[c for c in P_VALUE_COLS]].to_numpy()).all()
    for col in ["PValue_class1<class2", "PValue_class1>class2"]:
        assert res[col].between(0.0, 1.0).all()
    assert (
        (res[["adj.P.Val_class1<class2", "adj.P.Val_class1>class2"]] >= 0.0).all().all()
    )
    res2 = ana.rank_prod(df, [["a"], ["b"]], backend="py", method="product")
    pd.testing.assert_frame_equal(res, res2)


def test_two_sample_missing_values_and_custom_index():
    df = pd.DataFrame(
        {
            "a1": [1.0, 2.0, 3.0],
            "a2": [2.0, 3.0, 4.0],
            "b1": [0.0, 1.0, 2.0],
            "b2": [1.0, np.nan, 3.0],
        },
        index=[9, 4, 7],
    )
    res = ana.rank_prod(df, [["a1", "a2"], ["b1", "b2"]], backend="py", min_vv=2)
    assert list(res.index) == [9, 4, 7]
    assert pd.isna(res.loc[4, "RP"])
    assert res.loc[[9, 7], "RP"].notna().all()
