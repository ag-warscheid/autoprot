# -*- coding: utf-8 -*-
"""
Autoprot Analysis Functions.

@author: Wignand, Julian, Johannes

@documentation: Julian
"""

import os
import warnings
from typing import Literal

import numpy as np
import pandas as pd
import seaborn as sns
from gprofiler import GProfiler
from matplotlib import pylab as pl
from scipy.stats import t as t_dist
from scipy.stats import ttest_1samp, ttest_ind
from statsmodels.stats import multitest as mt

from autoprot import preprocessing as pp
from autoprot import r_helper

gp = GProfiler(user_agent="autoprot", return_dataframe=True)

# check where this is actually used and make it local
cmap = sns.diverging_palette(150, 275, s=80, l=55, n=9)

__all__ = ["ttest", "adjust_p", "cohen_d", "limma", "rank_prod"]


def ttest(
    df,
    reps,
    cond="",
    return_fc=True,
    adjust_p_vals=True,
    alternative="two-sided",
    logged=True,
):
    r"""
    Perform one or two sample ttest.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    reps : list of str or list of lists of str
        The replicates to be included in the statistical test.
        Either a list of the replicates or a list containing two list with the
        respective replicates.
    cond : str, optional
        The name of the condition.
        This is used for naming the returned results.
        The default is "".
    return_fc : bool, optional
        Whether to calculate the fold-change of the provided data.
        The processing of the fold-change can be controlled by the logged
        switch.
        The default is True.
    adjust_p_vals : bool, optional
        Whether to adjust P-values. The default is True.
    alternative : {'two-sided', 'less', 'greater'}, optional
        Defines the alternative hypothesis.
        The following options are available (default is 'two-sided'):

        * 'two-sided': the mean of the underlying distribution of the sample
          is different from the given population mean (`popmean`)
        * 'less': the mean of the underlying distribution of the sample is
          less than the given population mean (`popmean`)
        * 'greater': the mean of the underlying distribution of the sample is
          greater than the given population mean (`popmean`)
    logged: bool, optional
        Set to True if input values are log-transformed (or VSN normalised).
        This returns the difference between values as log_fc, otherwise
        values are log2 transformed to gain log_fc.
        Default is true.


    Returns
    -------
    df : pd.DataFrame
        Input dataframe with additional cols.

    Examples
    --------
    .. plot::
        :context: close-figs

        twitchVsmild = ['log2_Ratio H/M normalized BC18_1','log2_Ratio M/L normalized BC18_2',
                        'log2_Ratio H/M normalized BC18_3',
                        'log2_Ratio H/L normalized BC36_1','log2_Ratio H/M normalized BC36_2',
                        'log2_Ratio M/L normalized BC36_2']
        prot = pd.read_csv("../data/proteinGroups_minimal.zip", sep='\\t', low_memory=False)
        protRatio = prot.filter(regex=r"Ratio .\/. normalized").columns
        protLog = pp.log(prot, protRatio, base=2)
        prot_tt = ana.ttest(df=protLog, reps=twitchVsmild, cond="_TvM", return_fc=True, adjust_p_vals=True)
        prot_tt["pValue_TvM"].hist(bins=50)
        plt.show()

    .. plot::
        :context: close-figs

        df = pd.DataFrame({"a1":np.random.normal(loc=0, size=4000),
                  "a2":np.random.normal(loc=0, size=4000),
                  "a3":np.random.normal(loc=0, size=4000),
                  "b1":np.random.normal(loc=0.5, size=4000),
                  "b2":np.random.normal(loc=0.5, size=4000),
                  "b3":np.random.normal(loc=0.5, size=4000),})
        ana.ttest(df=df, reps=[["a1","a2", "a3"],["b1","b2", "b3"]])["pValue"].hist(bins=50)
        plt.show()
    """

    def one_samp_ttest(x):
        if np.count_nonzero(~np.isnan(x)) < 2:
            return np.nan
        return ttest_1samp(x, nan_policy="omit", alternative=alternative, popmean=0)[1]

    def two_samp_ttest(x):
        return ttest_ind(
            x[: len(reps[0])],
            x[len(reps[0]) :],
            alternative=alternative,
            nan_policy="omit",
        )[1]

    if isinstance(reps[0], list) and len(reps) == 2:
        print("Performing two-sample t-Test")
        df[f"pValue{cond}"] = (
            df[reps[0] + reps[1]].apply(lambda x: two_samp_ttest(x), 1).astype(float)
        )

        pvals = df[f"pValue{cond}"].values
        # replace values <= 0 with nan to avoid division by zero
        pvals[pvals <= 0] = np.nan
        # calculate -log10 of p-values
        df[f"score{cond}"] = -np.log10(pvals)
        if return_fc:
            if logged:
                df[f"logFC{cond}"] = (
                    pd.DataFrame(df[reps[0]].values - df[reps[1]].values).mean(1).values
                )
            else:
                df[f"logFC{cond}"] = np.log2(
                    pd.DataFrame(df[reps[0]].values / df[reps[1]].values).mean(1)
                ).values

    else:
        print("Performing one-sample t-Test")
        df[f"pValue{cond}"] = (
            df[reps].apply(lambda x: one_samp_ttest(x), 1).astype(float)
        )

        df[f"score{cond}"] = -np.log10(df[f"pValue{cond}"])
        if return_fc:
            df[f"logFC{cond}"] = (
                df[reps].mean(1) if logged else np.log2(df[reps].mean(1))
            )
    if adjust_p_vals:
        adjust_p(df, f"pValue{cond}")
    return df


def adjust_p(df, p_col, method="fdr_bh"):
    # noinspection PyUnresolvedReferences
    r"""
    Use statsmodels.multitest on dataframes.

    Note: when nan in p-value this function will return only nan.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    p_col : str
        column containing p-values for correction.
    method : str, optional
        'b': 'Bonferroni',
        's': 'Sidak',
        'h': 'Holm',
        'hs': 'Holm-Sidak',
        'sh': 'Simes-Hochberg',
        'ho': 'Hommel',
        'fdr_bh': 'FDR Benjamini-Hochberg',
        'fdr_by': 'FDR Benjamini-Yekutieli',
        'fdr_tsbh': 'FDR 2-stage Benjamini-Hochberg',
        'fdr_tsbky': 'FDR 2-stage Benjamini-Krieger-Yekutieli',
        'fdr_gbs': 'FDR adaptive Gavrilov-Benjamini-Sarkar'
        The default is "fdr_bh".

    Returns
    -------
    df : pd.DataFrame
        The input dataframe with adjusted p-values.
        The dataframe will have a column named "adj.{pCol}"

    Examples
    --------
    >>> twitchVsmild = ['log2_Ratio H/M normalized BC18_1','log2_Ratio M/L normalized BC18_2',
    ...                 'log2_Ratio H/M normalized BC18_3',
    ...                 'log2_Ratio H/L normalized BC36_1','log2_Ratio H/M normalized BC36_2',
    ...                 'log2_Ratio M/L normalized BC36_2']
    >>> prot = pd.read_csv("_static/testdata/03_proteinGroups_minimal.zip", sep='\t', low_memory=False)
    >>> protRatio = prot.filter(regex="Ratio .\/. normalized")
    >>> protLog = pp.log(prot, protRatio, base=2)
    >>> prot_tt = ana.ttest(df=protLog, reps=twitchVsmild, cond="TvM", mean=True, adjust_p_vals=False)
    >>> prot_tt_adj = ana.adjust_p(prot_tt, p_col="pValue_TvM")
    >>> prot_tt_adj.filter(regex='pValue').head()
       pValue_TvM  adj.pValue_TvM
    0         NaN             NaN
    1    0.947334        0.966514
    2         NaN             NaN
    3         NaN             NaN
    4    0.031292        0.206977
    """
    # indices of rows containing values
    idx = df[df[p_col].notnull()].index
    # init new col with for adjusted p-values
    df[f"adj.{p_col}"] = np.nan
    # apply correction for selected rows
    df.loc[idx, f"adj.{p_col}"] = mt.multipletests(df[p_col].loc[idx], method=method)[1]
    return df


def cohen_d(df, group1, group2):
    """
    Calculate Cohen's d effect size for two groups.

    Parameters
    ----------
    df : pd.Dataframe
        Input dataframe.
    group1 : str
        Colname for group1.
    group2 : str
        Colname for group2.

    Returns
    -------
    df : pd.Dataframe
        Input dataframe with a new column "cohenD".

    Notes
    -----
    Cohen's d is defined as the difference between two means divided by a standard deviation for the data.
    Note that the pooled standard deviation here is calculated differently than
    originally proposed by Cohen.

    References
    ----------
    [1] Cohen, Jacob (1988). Statistical Power Analysis for the Behavioral Sciences. Routledge.
    [2] https://www.doi.org/10.22237/jmasm/1257035100

    """
    mean1 = df[group1].mean(1).values
    std1 = df[group1].std(1).values
    mean2 = df[group2].mean(1).values
    std2 = df[group2].std(1).values
    # TODO: the pooled sd here is calculated omitting the sample sizes n
    # This is not exactly what was proposed for cohens d: https://en.wikipedia.org/wiki/Effect_size
    sd_pooled = np.sqrt((std1**2 + std2**2) / 2)
    df["cohenD"] = (abs(mean1 - mean2)) / sd_pooled
    return df


def limma(
    df: pd.DataFrame,
    reps: list[list[str]],
    cond: str = "",
    custom_design: str = None,
    coef: str = None,
    print_r: bool = False,
    return_cols: bool = False,
    backend: Literal["r", "R", "py", "Py", "PY"] = "r",
):
    # sourcery skip: extract-method, inline-immediately-returned-variable
    # noinspection PyUnresolvedReferences
    r"""
    Perform moderated ttest as implemented in R LIMMA.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    reps : list of lists of str
        Column names of the replicates.
        Common replicates are grouped together in a single list.
    cond : str, optional
        Term to append to the newly generated colnames.
        The default is "".
    custom_design : str, optional
        Path to custom design file.
        The default is None.
    coef : str, optional
        The coefficients serving as the basis for calculating p-vlaues and fold-changes from the eBayes.
        Must refer to design matrix colnames. If no custom design is specified the default coeficient is "coef".
        Differences are indicated e.g. by "CondA-CondB". See https://rdrr.io/bioc/limma/man/toptable.html for details.
        With ``backend='r'`` the string is passed to limma's ``makeContrasts`` as-is. With
        ``backend='py'`` it is passed to limma_py's ``make_contrasts``, which evaluates it as a
        Python expression against the design matrix column names, so the column names of a
        custom design must be valid Python identifiers for the contrasts to be parsed.
        Note that limma_py parses the string with Python's ``eval``: do not pass untrusted
        input as ``coef``.
        The default is None.
    print_r : bool, optional
        Whether to print the R output.
        The default is False.
        Only has an effect when ``backend='r'``.
    return_cols : bool, optional
        Whether to return the columns of the output DataFrame excluding "UID".
    backend : {'r', 'py'}, optional
        The default is 'r'. The value is case insensitive, so 'R' is also accepted.

        - 'r': uses the R limma package via a local R installation (as before).
        - 'py': uses the pure Python `limma_py` package (https://github.com/wd1566/limma_py), which
          re-implements limma in Python, without requiring an R installation. Requires the
          `limma_py` package to be installed, e.g. with `pip install limma_py` (or `pip install
          autoprot[limma]`).

        Notes on the 'py' backend:

        - limma_py does not implement the unequal-degrees-of-freedom variance moderation
          (`fitFDistUnequalDF1`) that R limma applies to genes with different numbers of valid
          observations (e.g. due to missing values). The 'py' backend therefore always uses the
          legacy `fitFDist` path instead. logFC estimates agree between backends up to floating-point
          precision (they are least-squares solutions to the same problem), but moderated t
          statistics/p-values may differ from `backend='r'` whenever any gene has missing values.
        - Non-numeric cells are treated as missing values (with a `UserWarning`); use np.nan or
          clean the data upstream if that is not intended.
        - Confidence intervals (CI.L/CI.R) and FDR-adjusted p-values (adj.P.Val) are computed
          outside of limma_py in a way that matches the R output (NaN p-values are ignored when
          adjusting).

    Returns
    -------
    df : pd.DataFrame
        The input dataframe with additional columns.
    list [str] | None
        If return_cols is True, returns the columns of the output DataFrame excluding "UID".

    Notes
    -----
    A custom design matriox has rows corresponding to arrays and columns to coefficients to be estimated
    can be provided using customDesign.
    If customDesign is the unit vector meaning that the arrays are treated as replicates.
    See: https://www.rdocumentation.org/packages/limma/versions/3.28.14/topics/lmFit

    Examples
    --------
    >>> data = pd.DataFrame({"a1":np.random.normal(loc=0, size=4000),
    ...                      "a2":np.random.normal(loc=0, size=4000),
    ...                      "a3":np.random.normal(loc=0, size=4000),
    ...                      "b1":np.random.normal(loc=0.5, size=4000),
    ...                      "b2":np.random.normal(loc=0.5, size=4000),
    ...                      "b3":np.random.normal(loc=0.5, size=4000),})
    >>> testRes = ana.limma(df=data, reps=[["a1","a2", "a3"],["b1","b2", "b3"]], cond="_test")
    >>> testRes["P.Value_test"].hist()

    .. plot::
        :context: close-figs

        import autoprot.analysis as ana

        df = pd.DataFrame({"a1":np.random.normal(loc=0, size=4000),
                           "a2":np.random.normal(loc=0, size=4000),
                           "a3":np.random.normal(loc=0, size=4000),
                           "b1":np.random.normal(loc=0.5, size=4000),
                           "b2":np.random.normal(loc=0.5, size=4000),
                           "b3":np.random.normal(loc=0.5, size=4000),})
        testRes = ana.limma(df, reps=[["a1","a2", "a3"],["b1","b2", "b3"]], cond="_test")
        testRes["P.Value_test"].hist()
        plt.show()

    """
    # check input dtypes
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.shape[0] == 0:
        raise ValueError("df has no rows")

    backend = str(backend).lower()
    if backend not in ("r", "py"):
        raise ValueError(
            'Please supply either "r" or "py" as value for the backend argument'
        )

    df = df.copy()

    # limma handles fold-change calculation opposite to all other autoprot tools
    # this changes the order for function consistency
    if isinstance(reps[0], list) and len(reps) == 2:
        reps = reps[::-1]

    if "UID" not in df.columns:
        df["UID"] = range(1, df.shape[0] + 1)

    if backend == "py":
        if print_r:
            warnings.warn(
                "print_r has no effect when backend='py' (no R output is produced)",
                stacklevel=2,
            )
        return _limma_py(
            df,
            reps,
            cond=cond,
            custom_design=custom_design,
            coef=coef,
            return_cols=return_cols,
        )

    d = os.getcwd()

    RFUNCTIONS, R = r_helper.return_r_path()

    data_loc, output_loc, hashstring = r_helper.generate_paths_for_r(
        df, reps, write_csv=False, return_hash=True, tool="_limma"
    )

    # flatten in case of two sample
    pp.to_csv(df[["UID"] + list(pl.flatten(reps))], data_loc)

    # Normally no custom_design is provided
    if custom_design is None:
        design_loc = d + f"/{hashstring}_design.csv"
        # if two lists are provided with reps, this likely is a twoSample test
        if isinstance(reps[0], list) and len(reps) == 2:
            print("LIMMA: Assuming a two sample test with:")
            print("Sample 1: {}".format(", ".join(["\n\t" + x for x in reps[0]])))
            print("Sample 2: {}".format(", ".join(["\n\t" + x for x in reps[1]])))
            test = "twoSample"
            design = pd.DataFrame(
                {
                    "Intercept": [1] * (len(reps[0]) + len(reps[1])),
                    "coef": [0] * len(reps[0]) + [1] * len(reps[1]),
                }
            )
            # =============================================================================
            #             creates a design matrix such as
            #                 Intercept  coef
            #              0          1     0
            #              1          1     0
            #              2          1     0
            #              3          1     1
            #              4          1     1
            #              5          1     1
            # =============================================================================
            print("Using design matrix:\n")
            print(design.to_markdown())

            # save the design for R to read
            pp.to_csv(design, design_loc)
        else:
            test = "oneSample"
            print("LIMMA: Assuming a one sample test")
            # The R function will generate a design matrix corresponding to
            # ones
    else:
        print("LIMMA: Assuming a custom design test with:")
        print(f"Design specified at {custom_design}")
        print("Columns: {}".format("\n\t".join(list(pl.flatten(reps)))))

        design = pd.read_csv(custom_design, sep="\t")
        print("Using design matrix:\n")
        print(design.to_markdown())

        test = "custom"
        design_loc = custom_design

    command = [
        R,
        "--vanilla",
        RFUNCTIONS,
        "limma",
        data_loc,
        output_loc,
        test,
        design_loc,
        coef or "",
    ]

    r_helper.run_r_command(command, print_r)

    res = pp.read_csv(output_loc)

    return r_helper.merge_data_from_r(
        res,
        df,
        cond,
        locs_to_remove=(
            [data_loc, output_loc, design_loc]
            if custom_design is None
            else [data_loc, output_loc]
        ),
        return_cols=return_cols,
    )


def _limma_py(
    df: pd.DataFrame,
    reps: list,
    cond: str = "",
    custom_design: str = None,
    coef: str = None,
    return_cols: bool = False,
):
    """
    Perform the limma analysis using the pure Python `limma_py` package.

    This is the implementation behind ``backend='py'`` in `limma`. ``df`` is expected
    to already carry a "UID" column and ``reps`` to already have been ordered according
    to the limma convention of `limma`.
    """
    try:
        import limma_py
    except ImportError as e:
        raise ImportError(
            "limma with backend='py' requires the 'limma_py' package "
            "(https://github.com/wd1566/limma_py). Install it with `pip install limma_py` "
            "(or `pip install autoprot[limma]`), or use backend='r' (default) to run "
            "limma through a local R installation."
        ) from e

    flat_reps = list(pl.flatten(reps))

    # build the design matrix (mirrors the R implementation)
    if custom_design is None:
        # if two lists are provided with reps, this likely is a twoSample test
        if isinstance(reps[0], list) and len(reps) == 2:
            print("LIMMA: Assuming a two sample test with:")
            print("Sample 1: {}".format(", ".join(["\n\t" + x for x in reps[0]])))
            print("Sample 2: {}".format(", ".join(["\n\t" + x for x in reps[1]])))
            design = pd.DataFrame(
                {
                    "Intercept": [1] * (len(reps[0]) + len(reps[1])),
                    "coef": [0] * len(reps[0]) + [1] * len(reps[1]),
                }
            )
            print("Using design matrix:\n")
            print(design.to_markdown())
        else:
            print("LIMMA: Assuming a one sample test")
            # design corresponding to a unit vector, i.e. the arrays are treated as replicates
            design = pd.DataFrame({"coef": [1] * len(flat_reps)})
    else:
        print("LIMMA: Assuming a custom design test with:")
        print(f"Design specified at {custom_design}")
        print("Columns: {}".format("\n\t".join(flat_reps)))
        design = pd.read_csv(custom_design, sep="\t")
        print("Using design matrix:\n")
        print(design.to_markdown())

    if design.shape[0] != len(flat_reps):
        raise ValueError(
            f"The design matrix has {design.shape[0]} rows but {len(flat_reps)} samples "
            "were passed in `reps`. Each row of the design matrix must correspond to one "
            "sample."
        )

    # expression matrix: genes (rows, indexed by UID) x samples (columns)
    sub = df.set_index("UID")[flat_reps]
    numeric = sub.apply(pd.to_numeric, errors="coerce")
    bad_cols = [c for c in flat_reps if (sub[c].notna() & numeric[c].isna()).any()]
    if bad_cols:
        n_bad = int(sum((sub[c].notna() & numeric[c].isna()).sum() for c in bad_cols))
        warnings.warn(
            f"{n_bad} non-numeric value(s) in column(s) {bad_cols} were treated as missing "
            "data. Cast them explicitly or clean them upstream if this is not intended.",
            stacklevel=2,
        )
    expr = pd.DataFrame(
        numeric.to_numpy(dtype=np.float64),
        index=sub.index,
        columns=flat_reps,
    )

    # TODO: Revisit upstream lmFit's empty-slice warning for all-missing rows.
    fit = limma_py.lmFit(expr, design)

    # TODO: Use unequal-df moderation when limma_py supports fitFDistUnequalDF1.
    # limma_py does not implement the unequal degrees of freedom variance moderation
    # (fitFDistUnequalDF1) that R limma applies when genes have different numbers of
    # valid observations (e.g. due to missing values). The legacy fitFDist path handles
    # unequal residual degrees of freedom and is used instead.
    df_resid = np.asarray(fit["df_residual"], dtype=float)
    if df_resid.size and np.any(df_resid != df_resid[0]):
        warnings.warn(
            "Some genes have different residual degrees of freedom (e.g. due to missing "
            "values). limma_py does not implement limma's fitFDistUnequalDF1, so the "
            "legacy fitFDist variance moderation is used instead; moderated statistics "
            "may differ slightly from backend='r'.",
            stacklevel=2,
        )

    if coef:
        # TODO: Track an upstream fix for make_contrasts using eval; untrusted coef
        # strings can execute arbitrary Python code.
        try:
            contrasts = limma_py.make_contrasts(coef, levels=design)
        except Exception as e:
            raise ValueError(
                f"Contrast {coef!r} could not be parsed against the design matrix "
                f"columns {list(design.columns)}. With backend='py', limma_py evaluates "
                "the contrast as a Python expression, so design matrix column names "
                f"must be valid Python identifiers. Original error: {e}"
            ) from e
        # TODO: Track upstream replacement of np.matrix in contrasts_fit, which
        # currently emits NumPy deprecation warnings.
        fit = limma_py.contrasts_fit(fit, contrasts)
        # TODO: Track upstream eBayes' bitwise inversion of bools, deprecated in
        # Python and scheduled for removal in Python 3.16.
        eb = limma_py.eBayes(fit, legacy=True)
        coef_col = 0  # the contrast matrix replaces the original coefficients
    else:
        eb = limma_py.eBayes(fit, legacy=True)
        if "coef" in design.columns:
            coef_col = list(design.columns).index("coef")
        else:
            raise ValueError(
                "limma with a custom design requires either a column called 'coef' in the "
                f"design matrix or an explicit `coef` argument (e.g. 'CondA-CondB'). "
                f"Design columns: {list(design.columns)}"
            )

    # extract results for all genes preserving the input row order
    n_genes = expr.shape[0]
    res = limma_py.toptable(
        eb, coef=[coef_col], number=n_genes, sort_by="none", adjust_method="BH"
    )

    # TODO: Use limma_py's adjusted p-values if upstream handles missing p-values.
    # limma_py propagates NaN p-values to the adjusted p-values; adjust ignoring
    # NaN p-values instead (matching R's p.adjust)
    pvals = res["P.Value"].to_numpy(dtype=np.float64)
    adj = np.full(n_genes, np.nan)
    ok = ~np.isnan(pvals)
    if ok.any():
        adj[ok] = mt.multipletests(pvals[ok], method="fdr_bh")[1]
    res["adj.P.Val"] = adj

    # TODO: Use limma_py's confint when its confidence-interval path is fixed.
    # confidence intervals (limma_py's confint code path is not usable; computed here
    # the same way limma computes them: logFC +/- t_{0.975, df_total} * SE)
    stdev_unscaled = np.asarray(eb["stdev_unscaled"], dtype=np.float64)
    s2_post = np.asarray(eb["s2_post"], dtype=np.float64).reshape(-1)
    df_total = np.asarray(eb["df_total"], dtype=np.float64).reshape(-1)
    se = np.sqrt(s2_post) * stdev_unscaled[:, coef_col]
    margin = se * t_dist.ppf(0.975, df_total)
    logfc = res["logFC"].to_numpy(dtype=np.float64)
    res["CI.L"] = logfc - margin
    res["CI.R"] = logfc + margin

    res = res.drop(columns=["ID"], errors="ignore")
    res["UID"] = df["UID"].to_numpy()

    # match the column order of the R backend output
    ordered = ["logFC", "CI.L", "CI.R", "AveExpr", "t", "P.Value", "adj.P.Val", "B"]
    res = res[[c for c in ordered if c in res.columns] + ["UID"]]

    return r_helper.merge_data_from_r(
        res,
        df,
        cond,
        locs_to_remove=[],
        return_cols=return_cols,
    )


def rank_prod(
    df,
    reps,
    cond="",
    print_r=False,
    correct_fc=True,
    min_vv=1,
    return_cols=False,
    backend: Literal["r", "R", "py", "Py", "PY"] = "r",
    method: Literal["product", "sum"] = "product",
):
    """
    Perform rank product or rank sum testing as in the R RankProd package.

    Supports one- and two-sample tests. Up- and downregulated genes are tested
    separately, yielding two p-values.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    reps : list of str or list of lists of str
        Replicate column names. Use a flat list for a one-sample test, or two
        lists for a two-sample test.
    cond : str, optional
        Term to append to the newly generated colnames.
        The default is "".
    print_r : bool, optional
        Whether to print the R output.
        The default is False.
    correct_fc : bool, optional
        The rankProd package does not calculate fold-changes for rows with
        missing values (p Values are calculated). If correct_fc is False
        the original fold changes from rankProd are return, else fold
        changes are calculated for all values after ignoring NaNs.
    min_vv : int, optional
        Minimum number of valid values for a row to be considered.
        The default is 1.
    return_cols : bool, optional
        Whether to return the names of the added columns.
    backend : {'r', 'py'}, optional
        Use R (the default) or the Python implementation. ``print_r`` only
        applies to the R backend.
    method : {'product', 'sum'}, optional
        Perform the RankProd rank-product test (the default) or the legacy
        rank-sum test. ``sum`` reports the arithmetic mean rank as ``RS``;
        ``product`` reports its geometric counterpart as ``RP``.

    Returns
    -------
    df : pd.DataFrame
        Input dataframe with additional columns from RankProd.

    Notes
    -----
    ``method='product'`` is the default; previous versions used the rank sum,
    which remains available as ``method='sum'``. The reported statistic is the
    geometric or arithmetic mean of the directional ranks respectively. Product
    p-values use the geometric mean of RankProd's lower and upper bounds.
    The adjusted p-values are percentages of false positives (PFP), not BH
    adjusted p-values. RankProd breaks ties in input order. In two-sample
    tests the Python and R implementations use different random number
    generators for pairing replicates, so results can differ. Both backends
    replace missing measurements with a pooled row median before ranking.

    """

    backend = str(backend).lower()
    method = str(method).lower()
    if backend not in ("r", "py"):
        raise ValueError(
            'Please supply either "r" or "py" as value for the backend argument'
        )
    if method not in ("product", "sum"):
        raise ValueError(
            'Please supply either "product" or "sum" as value for the method argument'
        )
    if not reps:
        raise ValueError("reps must contain at least one replicate")
    if (
        not isinstance(min_vv, (int, np.integer))
        or isinstance(min_vv, (bool, np.bool_))
        or min_vv < 1
    ):
        raise ValueError("min_vv must be a positive integer")
    if isinstance(reps[0], list) and len(reps) == 1:
        reps = reps[0]
    if not reps or (isinstance(reps[0], list) and any(not group for group in reps)):
        raise ValueError("each group must contain at least one replicate")

    df = df.copy()
    if "UID" not in df.columns:
        df["UID"] = range(1, df.shape[0] + 1)

    if isinstance(reps[0], list) and len(reps) > 2:
        raise ValueError(
            "rankProd: Only up to two sample tests are supported. Please change the reps input."
        )
    elif isinstance(reps[0], list) and len(reps) == 2:
        print("rankProd: Assuming a two sample test with:")
        enough_vvs = (df[reps[0]].notnull().sum(axis=1) >= min_vv) & (
            df[reps[1]].notnull().sum(axis=1) >= min_vv
        )

        class_labels = [
            0,
        ] * len(reps[0]) + [
            1,
        ] * len(reps[1])
        print("Sample 1: {}".format(", ".join(["\n\t" + x for x in reps[0]])))
        print("Sample 2: {}".format(", ".join(["\n\t" + x for x in reps[1]])))
        print(f"Class labels: {', '.join([str(x) for x in class_labels])}")
    else:
        print("rankProd: Assuming a one sample test")
        enough_vvs = df[reps].notnull().sum(axis=1) >= min_vv
        class_labels = [
            1,
        ] * len(reps)

    if enough_vvs.any():
        print(
            f"rankProd: {len(df) - enough_vvs.sum()} rows with less than {min_vv} valid values per rep were ignored"
        )
    selected = df[enough_vvs].copy()
    result_columns = [
        "RP" if method == "product" else "RS",
        "logFC",
        "PValue_class1<class2",
        "PValue_class1>class2",
        "adj.P.Val_class1<class2",
        "adj.P.Val_class1>class2",
    ]
    locs_to_remove = []
    if backend == "py":
        if print_r:
            warnings.warn(
                "print_r has no effect when backend='py' (no R output is produced)",
                stacklevel=2,
            )
        from autoprot.analysis._rank_prod import _rank_prod_py_core

        if selected.empty:
            res = pd.DataFrame(columns=result_columns)
        else:
            group_sizes = (
                (len(reps[0]), len(reps[1])) if isinstance(reps[0], list) else None
            )
            values = selected[list(pl.flatten(reps))].to_numpy(dtype=float)
            res = pd.DataFrame(
                _rank_prod_py_core(
                    values,
                    group_sizes,
                    method="rank_product" if method == "product" else "rank_sum",
                ),
                columns=result_columns,
            )
        res["UID"] = selected["UID"].to_numpy()
    elif selected.empty:
        res = pd.DataFrame(columns=result_columns + ["UID"])
    else:
        RFUNCTIONS, R = r_helper.return_r_path()
        data_loc, output_loc = r_helper.generate_paths_for_r(
            df, reps, write_csv=False, tool="_rank_prod"
        )
        pp.to_csv(selected[["UID"] + list(pl.flatten(reps))], data_loc)
        command = [
            R,
            "--vanilla",
            RFUNCTIONS,
            "rankProd",
            data_loc,
            output_loc,
            ",".join([str(x) for x in class_labels]) + f"#{method}",
        ]
        r_helper.run_r_command(command, print_r)
        res = pp.read_csv(output_loc)
        locs_to_remove = [data_loc, output_loc]

    df, cols = r_helper.merge_data_from_r(
        res,
        df,
        cond,
        locs_to_remove=locs_to_remove,
        return_cols=True,
    )

    if correct_fc:
        if isinstance(reps[0], list) and len(reps) == 2:
            # Column must be called logFC as this is also the column name returned by RankProd
            df["logFC" + cond] = df[reps[0]].mean(axis=1, skipna=True) - df[
                reps[1]
            ].mean(axis=1, skipna=True)
        else:
            df["logFC" + cond] = df[reps].mean(axis=1, skipna=True)

    if return_cols:
        return df, cols
    return df
