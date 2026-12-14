"""Tests for quantile normalization backend selection and results."""

import numpy as np
import pandas as pd
import pytest

from autoprot import preprocessing as pp
from autoprot import r_helper


@pytest.mark.parametrize("cols", [["C3", "C1", "C2"], pd.Index(["C3", "C1", "C2"])])
def test_python_backend_normalizes_columns_and_ties(cols, monkeypatch, capsys):
    def no_r():
        pytest.fail("Python backend must not use R")

    monkeypatch.setattr(r_helper, "return_r_path", no_r)
    df = pd.DataFrame(
        {
            "C1": [5, 2, 3, 4],
            "C2": [4, 1, 4, 2],
            "C3": [3, 4, 6, 8],
            "metadata": ["a", "b", "c", "d"],
        },
        index=["z", "x", "z", "w"],
    )
    original = df.copy()
    result, norm_cols = pp.quantile_norm(df, cols, return_cols=True, backend="PY")

    assert norm_cols == ["C3_normalized", "C1_normalized", "C2_normalized"]
    assert result.index.equals(original.index)
    pd.testing.assert_frame_equal(result[original.columns], original)
    assert result["UID"].tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(
        result[["C1_normalized", "C2_normalized", "C3_normalized"]],
        [[17 / 3, 31 / 6, 2], [2, 2, 3], [3, 31 / 6, 14 / 3], [14 / 3, 3, 17 / 3]],
    )
    assert not capsys.readouterr().out


def test_python_backend_preserves_duplicate_uids_and_missing_values():
    df = pd.DataFrame(
        {"UID": [8, 8, 3, 2], "a": [1.0, np.nan, 3.0, 4.0], "b": [4.0, 3.0, 2.0, 1.0]},
        index=[4, 1, 1, 3],
    )
    result = pp.quantile_norm(df, ["a", "b"], backend="py")

    assert result.index.equals(df.index)
    assert result["UID"].tolist() == df["UID"].tolist()
    np.testing.assert_allclose(
        result[["a_normalized", "b_normalized"]],
        [[1, np.nan], [np.nan, 3.5], [2.5, 2.5], [3.5, 1]],
        equal_nan=True,
    )


def test_python_backend_single_column():
    df = pd.DataFrame({"a": [3, 1, 1]})
    result = pp.quantile_norm(df, ["a"], backend="py")
    np.testing.assert_allclose(result["a_normalized"], df["a"])


def test_invalid_backend_fails_before_modifying_input():
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="backend"):
        pp.quantile_norm(df, ["a"], backend="invalid")
    assert "UID" not in df


def test_default_backend_still_calls_r(monkeypatch, tmp_path):
    data_path = tmp_path / "input.tsv"
    output_path = tmp_path / "output.tsv"
    calls = []
    monkeypatch.setattr(r_helper, "return_r_path", lambda: ("functions.R", "Rscript"))
    monkeypatch.setattr(
        r_helper,
        "generate_paths_for_r",
        lambda df, cols, tool: (str(data_path), str(output_path)),
    )
    monkeypatch.setattr(pp, "to_csv", lambda df, path: data_path.touch())

    def run_r(command, print_r):
        calls.append((command, print_r))
        output_path.touch()

    monkeypatch.setattr(r_helper, "run_r_command", run_r)
    monkeypatch.setattr(
        pp, "read_csv", lambda path: pd.DataFrame({"UID": [1, 2], "a": [2.0, 3.0]})
    )
    df = pd.DataFrame({"a": [1.0, 4.0]})
    result, cols = pp.quantile_norm(df, pd.Index(["a"]), return_cols=True, print_r=True)

    assert calls == [
        (
            [
                "Rscript",
                "--vanilla",
                "functions.R",
                "quantile",
                str(data_path),
                str(output_path),
            ],
            True,
        )
    ]
    assert cols == ["a_normalized"]
    assert result["a_normalized"].tolist() == [2.0, 3.0]
    assert not data_path.exists()
    assert not output_path.exists()
