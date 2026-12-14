# -*- coding: utf-8 -*-
"""
Tests for the pure Python (``backend='py'``) implementation of
``autoprot.analysis.stat_test.limma`` based on the ``limma_py`` package.

These tests exercise the ``py`` backend without requiring an R installation.
Where relevant, they also check that the default ``backend='R'`` dispatch
path is left untouched.
"""

import sys

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats import multitest as mt

import autoprot.analysis as ana
from autoprot import r_helper

EXPECTED_SUFFIX_COLS = [
    "logFC",
    "CI.L",
    "CI.R",
    "AveExpr",
    "t",
    "P.Value",
    "adj.P.Val",
    "B",
]


@pytest.fixture()
def one_sample_df():
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "r1": rng.normal(0.5, 1.0, 60),
            "r2": rng.normal(0.5, 1.0, 60),
            "r3": rng.normal(0.5, 1.0, 60),
        }
    )


@pytest.fixture()
def two_sample_df():
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "a1": rng.normal(0.0, 1.0, 60),
            "a2": rng.normal(0.0, 1.0, 60),
            "a3": rng.normal(0.0, 1.0, 60),
            "b1": rng.normal(1.5, 1.0, 60),
            "b2": rng.normal(1.5, 1.0, 60),
            "b3": rng.normal(1.5, 1.0, 60),
        }
    )


# ---------------------------------------------------------------------------
# basic one/two sample behaviour
# ---------------------------------------------------------------------------


def test_one_sample_output_columns(one_sample_df):
    res = ana.limma(
        df=one_sample_df, reps=[["r1", "r2", "r3"]], cond="_os", backend="py"
    )
    expected = list(one_sample_df.columns) + [c + "_os" for c in EXPECTED_SUFFIX_COLS]
    assert list(res.columns) == expected
    assert res.shape == (one_sample_df.shape[0], len(expected))
    # UID must not leak into the output
    assert "UID" not in res.columns


def test_one_sample_no_cond_suffix(one_sample_df):
    res = ana.limma(df=one_sample_df, reps=[["r1", "r2", "r3"]], backend="py")
    for col in EXPECTED_SUFFIX_COLS:
        assert col in res.columns


def test_one_sample_logfc_equals_row_means(one_sample_df):
    res = ana.limma(df=one_sample_df, reps=[["r1", "r2", "r3"]], backend="py")
    assert np.allclose(res["logFC"], one_sample_df[["r1", "r2", "r3"]].mean(axis=1))


def test_two_sample_output_columns(two_sample_df):
    res = ana.limma(
        df=two_sample_df,
        reps=[["a1", "a2", "a3"], ["b1", "b2", "b3"]],
        cond="_ts",
        backend="py",
    )
    expected = list(two_sample_df.columns) + [c + "_ts" for c in EXPECTED_SUFFIX_COLS]
    assert list(res.columns) == expected
    # UID must not leak into the output
    assert "UID" not in res.columns


def test_two_sample_logfc_sign(two_sample_df):
    # limma expects the fold-change in the opposite order; autoprot reverses
    # the reps internally so that logFC ~ mean(first group) - mean(second group)
    res = ana.limma(
        df=two_sample_df,
        reps=[["a1", "a2", "a3"], ["b1", "b2", "b3"]],
        backend="py",
    )
    expected = two_sample_df[["a1", "a2", "a3"]].mean(axis=1) - two_sample_df[
        ["b1", "b2", "b3"]
    ].mean(axis=1)
    assert np.allclose(res["logFC"], expected)


def test_two_sample_detects_shift(two_sample_df):
    res = ana.limma(
        df=two_sample_df,
        reps=[["a1", "a2", "a3"], ["b1", "b2", "b3"]],
        backend="py",
    )
    # group b is shifted by +1.5, so most p-values should be small
    assert (res["P.Value"] < 0.05).mean() > 0.5


def test_input_dataframe_not_mutated(one_sample_df):
    snapshot = one_sample_df.copy()
    ana.limma(df=one_sample_df, reps=[["r1", "r2", "r3"]], backend="py")
    pd.testing.assert_frame_equal(one_sample_df, snapshot)


# ---------------------------------------------------------------------------
# indices / row order
# ---------------------------------------------------------------------------


def test_row_order_preserved(two_sample_df):
    res = ana.limma(
        df=two_sample_df,
        reps=[["a1", "a2", "a3"], ["b1", "b2", "b3"]],
        backend="py",
    )
    # results must line up with the input row order, not be sorted by p-value
    expected = two_sample_df[["a1", "a2", "a3"]].mean(axis=1) - two_sample_df[
        ["b1", "b2", "b3"]
    ].mean(axis=1)
    assert np.allclose(res["logFC"], expected)
    pd.testing.assert_frame_equal(res[list(two_sample_df.columns)], two_sample_df)


def test_shuffled_input_rows_get_matching_results(two_sample_df):
    shuffled = two_sample_df.sample(frac=1.0, random_state=123).reset_index(drop=True)
    res_orig = ana.limma(
        df=two_sample_df,
        reps=[["a1", "a2", "a3"], ["b1", "b2", "b3"]],
        backend="py",
    )
    res_shuf = ana.limma(
        df=shuffled,
        reps=[["a1", "a2", "a3"], ["b1", "b2", "b3"]],
        backend="py",
    )
    # the set of logFC values must be identical regardless of row order
    assert np.allclose(
        np.sort(res_orig["logFC"].to_numpy()), np.sort(res_shuf["logFC"].to_numpy())
    )


def test_existing_uid_column_is_respected():
    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {
            "UID": [101, 205, 307, 409, 503, 607, 709, 811],
            "r1": rng.normal(0.5, 1.0, 8),
            "r2": rng.normal(0.5, 1.0, 8),
            "r3": rng.normal(0.5, 1.0, 8),
        }
    )
    res = ana.limma(df=df, reps=[["r1", "r2", "r3"]], backend="py")
    # UID is consumed internally and must not appear in the output
    assert "UID" not in res.columns
    assert res.shape[0] == df.shape[0]


def test_non_default_index_preserved(two_sample_df):
    df = two_sample_df.copy()
    df.index = [f"gene_{i}" for i in range(len(df))]
    res = ana.limma(df=df, reps=[["a1", "a2", "a3"], ["b1", "b2", "b3"]], backend="py")
    assert list(res.index) == list(df.index)


# ---------------------------------------------------------------------------
# return_cols
# ---------------------------------------------------------------------------


def test_return_cols_one_sample(one_sample_df):
    out = ana.limma(
        df=one_sample_df,
        reps=[["r1", "r2", "r3"]],
        cond="_rc",
        backend="py",
        return_cols=True,
    )
    assert isinstance(out, tuple) and len(out) == 2
    res, cols = out
    assert cols == [c + "_rc" for c in EXPECTED_SUFFIX_COLS]
    assert "UID" not in cols
    assert isinstance(res, pd.DataFrame)


def test_return_cols_without_cond(one_sample_df):
    res, cols = ana.limma(
        df=one_sample_df, reps=[["r1", "r2", "r3"]], backend="py", return_cols=True
    )
    assert cols == EXPECTED_SUFFIX_COLS


# ---------------------------------------------------------------------------
# p-values / confidence intervals
# ---------------------------------------------------------------------------


def test_adj_p_val_matches_bh_on_non_nan(two_sample_df):
    res = ana.limma(
        df=two_sample_df,
        reps=[["a1", "a2", "a3"], ["b1", "b2", "b3"]],
        backend="py",
    )
    ok = ~res["P.Value"].isna()
    expected = mt.multipletests(res["P.Value"][ok], method="fdr_bh")[1]
    assert np.allclose(res["adj.P.Val"][ok], expected)


def test_confidence_intervals_bracket_logfc(two_sample_df):
    res = ana.limma(
        df=two_sample_df,
        reps=[["a1", "a2", "a3"], ["b1", "b2", "b3"]],
        backend="py",
    )
    assert (res["CI.L"] <= res["logFC"]).all()
    assert (res["CI.R"] >= res["logFC"]).all()


# ---------------------------------------------------------------------------
# missing values
# ---------------------------------------------------------------------------


def test_missing_values_still_produce_results(one_sample_df):
    df = one_sample_df.copy()
    df.loc[0, "r1"] = np.nan
    with pytest.warns(UserWarning, match="residual degrees of freedom"):
        res = ana.limma(df=df, reps=[["r1", "r2", "r3"]], cond="_na", backend="py")
    assert res.shape[0] == df.shape[0]
    assert res["logFC_na"].notna().all()


def test_all_nan_gene_yields_nan_stats(one_sample_df):
    df = one_sample_df.copy()
    df.loc[0, ["r1", "r2", "r3"]] = np.nan
    with pytest.warns(UserWarning, match="residual degrees of freedom"):
        res = ana.limma(df=df, reps=[["r1", "r2", "r3"]], cond="_allnan", backend="py")
    assert np.isnan(res.loc[0, "logFC_allnan"])
    assert np.isnan(res.loc[0, "P.Value_allnan"])
    assert np.isnan(res.loc[0, "adj.P.Val_allnan"])
    # other genes must be unaffected
    assert res["P.Value_allnan"].iloc[1:].notna().all()
    assert res["adj.P.Val_allnan"].iloc[1:].notna().all()


# ---------------------------------------------------------------------------
# custom design / contrasts
# ---------------------------------------------------------------------------


def _write_design(path, frame):
    frame.to_csv(path, sep="\t", index=False)
    return str(path)


def test_custom_design_with_contrast(tmp_path, two_sample_df):
    design = pd.DataFrame(
        {
            "CondA": [1, 1, 1, 0, 0, 0],
            "CondB": [0, 0, 0, 1, 1, 1],
        }
    )
    design_loc = _write_design(tmp_path / "design.tsv", design)
    res = ana.limma(
        df=two_sample_df,
        reps=[["a1", "a2", "a3", "b1", "b2", "b3"]],
        cond="_cd",
        custom_design=design_loc,
        coef="CondA-CondB",
        backend="py",
    )
    expected = two_sample_df[["a1", "a2", "a3"]].mean(axis=1) - two_sample_df[
        ["b1", "b2", "b3"]
    ].mean(axis=1)
    assert np.allclose(res["logFC_cd"], expected)
    assert list(res.columns) == list(two_sample_df.columns) + [
        c + "_cd" for c in EXPECTED_SUFFIX_COLS
    ]


def test_custom_design_two_group_reps_are_reversed(tmp_path, two_sample_df):
    # with two-group reps the internal order is reversed (limma convention),
    # so the design matrix rows must correspond to the reversed column order
    design = pd.DataFrame(
        {
            "CondA": [1, 1, 1, 0, 0, 0],
            "CondB": [0, 0, 0, 1, 1, 1],
        }
    )
    design_loc = _write_design(tmp_path / "design.tsv", design)
    res = ana.limma(
        df=two_sample_df,
        reps=[["a1", "a2", "a3"], ["b1", "b2", "b3"]],
        cond="_rev",
        custom_design=design_loc,
        coef="CondA-CondB",
        backend="py",
    )
    # reversed order: b columns first -> CondA maps to b, so logFC = mean(b) - mean(a)
    expected = two_sample_df[["b1", "b2", "b3"]].mean(axis=1) - two_sample_df[
        ["a1", "a2", "a3"]
    ].mean(axis=1)
    assert np.allclose(res["logFC_rev"], expected)


def test_custom_design_without_coef_column_or_coef_arg_raises(tmp_path, two_sample_df):
    design = pd.DataFrame(
        {
            "CondA": [1, 1, 1, 0, 0, 0],
            "CondB": [0, 0, 0, 1, 1, 1],
        }
    )
    design_loc = _write_design(tmp_path / "design.tsv", design)
    with pytest.raises(ValueError, match="requires either a column called 'coef'"):
        ana.limma(
            df=two_sample_df,
            reps=[["a1", "a2", "a3", "b1", "b2", "b3"]],
            custom_design=design_loc,
            backend="py",
        )


def test_custom_design_with_coef_column_and_no_contrast(tmp_path, two_sample_df):
    design = pd.DataFrame({"Intercept": [1] * 6, "coef": [0, 0, 0, 1, 1, 1]})
    design_loc = _write_design(tmp_path / "design.tsv", design)
    res = ana.limma(
        df=two_sample_df,
        reps=[["a1", "a2", "a3", "b1", "b2", "b3"]],
        cond="_cc",
        custom_design=design_loc,
        backend="py",
    )
    expected = two_sample_df[["b1", "b2", "b3"]].mean(axis=1) - two_sample_df[
        ["a1", "a2", "a3"]
    ].mean(axis=1)
    assert np.allclose(res["logFC_cc"], expected)


def test_invalid_contrast_string_raises_value_error(tmp_path, two_sample_df):
    design = pd.DataFrame(
        {
            "CondA": [1, 1, 1, 0, 0, 0],
            "CondB": [0, 0, 0, 1, 1, 1],
        }
    )
    design_loc = _write_design(tmp_path / "design.tsv", design)
    with pytest.raises(ValueError, match="[Cc]ould not be parsed|unknown coefficient"):
        ana.limma(
            df=two_sample_df,
            reps=[["a1", "a2", "a3", "b1", "b2", "b3"]],
            custom_design=design_loc,
            coef="CondA -",
            backend="py",
        )


def test_unknown_contrast_column_raises_value_error(tmp_path, two_sample_df):
    design = pd.DataFrame(
        {
            "CondA": [1, 1, 1, 0, 0, 0],
            "CondB": [0, 0, 0, 1, 1, 1],
        }
    )
    design_loc = _write_design(tmp_path / "design.tsv", design)
    with pytest.raises(ValueError, match="[Cc]ould not be parsed|unknown coefficient"):
        ana.limma(
            df=two_sample_df,
            reps=[["a1", "a2", "a3", "b1", "b2", "b3"]],
            custom_design=design_loc,
            coef="NoSuchCol-CondB",
            backend="py",
        )


# ---------------------------------------------------------------------------
# validation / backend dispatch
# ---------------------------------------------------------------------------


def test_non_dataframe_input_raises_type_error():
    with pytest.raises(TypeError, match="df must be a pandas DataFrame"):
        ana.limma(df=[[1, 2, 3]], reps=[["a", "b"]], backend="py")


def test_invalid_backend_raises_value_error(one_sample_df):
    with pytest.raises(ValueError, match="backend"):
        ana.limma(df=one_sample_df, reps=[["r1", "r2", "r3"]], backend="python")


def test_backend_is_case_insensitive(one_sample_df):
    res = ana.limma(df=one_sample_df, reps=[["r1", "r2", "r3"]], backend="PY")
    assert "logFC" in res.columns


def test_py_backend_does_not_call_r(monkeypatch, one_sample_df):
    def _boom(*args, **kwargs):
        raise AssertionError("R backend must not be invoked for backend='py'")

    monkeypatch.setattr(r_helper, "return_r_path", _boom)
    monkeypatch.setattr(r_helper, "run_r_command", _boom)
    res = ana.limma(df=one_sample_df, reps=[["r1", "r2", "r3"]], backend="py")
    assert "logFC" in res.columns


def test_default_backend_dispatches_to_r(monkeypatch, one_sample_df):
    sentinel = RuntimeError("sentinel: R path was reached")

    def _boom(*args, **kwargs):
        raise sentinel

    monkeypatch.setattr(r_helper, "return_r_path", _boom)
    with pytest.raises(RuntimeError, match="sentinel"):
        ana.limma(df=one_sample_df, reps=[["r1", "r2", "r3"]])


def test_explicit_r_backend_dispatches_to_r(monkeypatch, one_sample_df):
    sentinel = RuntimeError("sentinel: R path was reached")

    def _boom(*args, **kwargs):
        raise sentinel

    monkeypatch.setattr(r_helper, "return_r_path", _boom)
    with pytest.raises(RuntimeError, match="sentinel"):
        ana.limma(df=one_sample_df, reps=[["r1", "r2", "r3"]], backend="R")


def test_invalid_backend_does_not_call_r(monkeypatch, one_sample_df):
    def _boom(*args, **kwargs):
        raise AssertionError("R backend must not be invoked for invalid backend")

    monkeypatch.setattr(r_helper, "return_r_path", _boom)
    with pytest.raises(ValueError):
        ana.limma(df=one_sample_df, reps=[["r1", "r2", "r3"]], backend="bogus")


def test_missing_limma_py_raises_import_error(monkeypatch, one_sample_df):
    monkeypatch.setitem(sys.modules, "limma_py", None)
    with pytest.raises(ImportError, match="limma_py"):
        ana.limma(df=one_sample_df, reps=[["r1", "r2", "r3"]], backend="py")
