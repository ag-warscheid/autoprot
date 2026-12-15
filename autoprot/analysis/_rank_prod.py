"""Standalone rank-sum/rank-product core corresponding to RankProd's RP.advance.

This is a close Python port of RankProd's ``RP.advance``/``rankprodbounds``
implementation, including its algorithmic structure. The original RankProd
license is restated verbatim:

    free for non-commercial users. Non-academic users MUST have requested
    from the author

Original license text: https://bioconductor.org/packages/release/bioc/licenses/RankProd/LICENSE

This implements the logged, single-origin, ``na.rm=True`` configuration used
by autoprot.  In two-class analyses the first group precedes the second in
the input.  Random pairing uses a locally seeded NumPy generator (seed 1337);
R's RNG and sampling algorithm differ, so unpaired results need not match R
even with the same seed.  No global random state is changed.

``method='rank_sum'`` reproduces RankProd's ``calculateProduct=FALSE`` path
(median of the per-pair mean of ordinal ranks, exact dice.sum.cdf p-values).
``method='rank_product'`` reproduces its ``calculateProduct=TRUE`` path with
the ``rankprodbounds`` p-value estimates (upper/lower tail recursion from
``updateparam``/``makeunique``; the geometric tail is their square root,
exactly as in R).  Ranks are R ordinal ranks (ties keep input order) in both
directions; ties are never averaged.
"""

import warnings
from math import comb, exp, fsum, isfinite, log

import numpy as np


def _ordinal_ranks(values: np.ndarray) -> np.ndarray:
    """R's order-based ranks: missing last/excluded, ties in input order."""
    ranks = np.full(values.shape, np.nan, dtype=float)
    for col in range(values.shape[1]):
        valid = np.flatnonzero(~np.isnan(values[:, col]))
        order = valid[np.argsort(values[valid, col], kind="stable")]
        ranks[order, col] = np.arange(1, len(order) + 1)
    return ranks


def _dice_sum_cdf(p: float, n: int, sides: int) -> float:
    """RankProd's dice.sum.cdf, including its fractional-sum interpolation.

    Its generalized binomial coefficients intentionally do not floor p;
    this matters when the median over random pairings is a fractional sum.
    Products are scaled by sides as they are formed to limit overflow.
    """
    if not isfinite(p) or sides < 1:
        return np.nan
    if p < n:
        return 0.0
    if p >= n * sides:
        return 1.0
    lower = p <= int(n * (sides + 1) / 2)
    count = int(np.floor((p - n if lower else sides * n - p) / sides))
    terms = []
    for i in range(count + 1):
        top = p - sides * i if lower else n * (sides + 1) - p - sides * i - 1
        term = 1.0
        for j in range(n):
            term *= (top - j) / (sides * (j + 1))
        terms.append((-1 if i % 2 else 1) * comb(n, i) * term)
    result = fsum(terms)
    return result if lower else 1.0 - result


def _makeunique(cell: dict) -> None:
    """Exact port of RankProd's ``makeunique`` for ``a``/``b``/``c`` vectors.

    Equal ``(a, b)`` pairs are merged, keeping the first occurrence, with the
    ``c`` coefficients summed in original index order.
    """
    a, b, c = cell["a"], cell["b"], cell["c"]
    index: dict[tuple[float, float], int] = {}
    unique_a: list[float] = []
    unique_b: list[float] = []
    for ai, bi in zip(a, b):
        key = (ai, bi)
        if key not in index:
            index[key] = len(unique_a)
            unique_a.append(ai)
            unique_b.append(bi)
    newc = [0.0] * len(unique_a)
    for ai, bi, ci in zip(a, b, c):
        newc[index[(ai, bi)]] += ci
    cell["a"], cell["b"], cell["c"] = unique_a, unique_b, newc


def _update_param(table: dict, n: int, k: int, j: int, delta: float) -> dict:
    """Exact port of RankProd's ``updateparam(param, n, k, j, Delta)``.

    ``table`` maps ``(k, j)`` to cells with keys ``a``/``b``/``c``/``d``/``e``;
    ``e is None`` marks an uncomputed cell (R checks ``length(...$e) == 0``).
    """
    cell = table.get((k, j))
    if cell is not None and cell["e"] is not None:
        return cell
    if j == 0:
        cell = {"a": [], "b": [], "c": [], "d": 0.0, "e": float(n) ** k}
        table[(k, j)] = cell
        return cell
    child00 = _update_param(table, n, k - 1, j - 1, delta)
    newa0 = [a + 1.0 for a in child00["a"]]
    newb0 = list(child00["b"])
    newc0 = [c_ / a_ for c_, a_ in zip(child00["c"], newa0)]
    a: list[float]
    b: list[float]
    c: list[float]
    if k == j:
        e = (1.0 - delta) * (1.0 - child00["e"])
        d = delta * child00["d"] + child00["e"]
        a = [1.0] + list(child00["a"]) + newa0
        b = [0.0] + list(child00["b"]) + newb0
        c = [child00["d"]] + [delta * c_ for c_ in child00["c"]] + newc0
    else:
        child01 = _update_param(table, n, k - 1, j, delta)
        logn = log(n)
        lognnkj = (k - j) * logn
        newa1 = [a + 1.0 for a in child01["a"]]
        newa = newa0 + newa1
        newb = newb0 + list(child01["b"])
        newc = newc0 + [-c_ / a_ for c_, a_ in zip(child01["c"], newa1)]
        e = n * child01["e"] + (delta - 1.0) * (child00["e"] - child01["e"])
        lognminb = [-b_ * logn for b_ in child00["b"]] + [
            (1.0 - b_) * logn for b_ in child01["b"]
        ]
        d = (
            delta * child00["d"]
            + (1.0 - delta) * child01["d"] / n
            + (child00["e"] - child01["e"]) / exp(lognnkj)
            - fsum(nc * (lm**na) for nc, lm, na in zip(newc, lognminb, newa))
        )
        a = [1.0, 1.0] + list(child00["a"]) + list(child01["a"]) + newa
        b = [0.0, 1.0] + list(child00["b"]) + list(child01["b"]) + newb
        c = (
            [child00["d"], -child01["d"]]
            + [delta * c_ for c_ in child00["c"]]
            + [(1.0 - delta) * c_ / n for c_ in child01["c"]]
            + newc
        )
    cell = {"a": a, "b": b, "c": c, "d": d, "e": e}
    _makeunique(cell)
    table[(k, j)] = cell
    return cell


def _rankprodbounds(rho: np.ndarray, n: int, k: int, delta: str) -> np.ndarray:
    """RankProd's exact ``rankprodbounds`` p-values.

    ``rho`` are the (non-integer) summed dice powers ``ranks_out**k`` as passed
    by R; ``n`` is the number of dice sides (rows left after bad-row removal)
    and ``k`` the replicate count (``nrep``).  ``delta`` is ``'upper'``,
    ``'lower'`` or ``'geometric'`` (square root of the upper and lower tails,
    exactly as R).  NaN entries yield NaN p-values; other entries must satisfy
    R's bounds check ``1 <= rho <= n**k + 1`` or a ``ValueError`` is raised.
    ``n < 2`` or ``k < 1`` have no useful RankProd interpretation and raise
    ``ValueError`` (the caller emits NaN p-values instead).
    """
    n, k = int(n), int(k)
    if n < 2 or k < 1:
        raise ValueError("n must be >= 2 and k must be >= 1")
    rho = np.asarray(rho, dtype=float)
    out = np.full(rho.shape, np.nan)
    valid = ~np.isnan(rho)
    if not valid.any():
        return out
    rhov = rho[valid]
    nk = float(n) ** k
    if np.any(rhov > nk + 1.0) or np.any(rhov < 1.0):
        raise ValueError("rho out of bounds")
    if delta == "geometric":
        out[valid] = np.sqrt(
            _rankprodbounds(rhov, n, k, "upper") * _rankprodbounds(rhov, n, k, "lower")
        )
        return out
    delta_num = {"upper": 1.0, "lower": 0.0}.get(delta)
    if delta_num is None:
        raise ValueError("delta must be 'upper', 'lower' or 'geometric'")
    logn = log(n)
    allj = np.ceil(-np.log(rhov) / logn + k).astype(np.int64)
    minj = int(allj.min())
    maxj = int(allj.max())
    table: dict[tuple[int, int], dict] = {}
    for j in range(minj, maxj + 1):
        _update_param(table, n, k, j, delta_num)
    vals = np.empty(rhov.shape)
    for jval in np.unique(allj):
        j = int(jval)
        iii = np.flatnonzero(allj == j)
        cell = table[(k, j)]
        sums = np.full(iii.shape[0], float(cell["e"]))
        if j != 0:
            thisrho = rhov[iii]
            a = np.asarray(cell["a"], dtype=float)
            b = np.asarray(cell["b"], dtype=float)
            c = np.asarray(cell["c"], dtype=float)
            sums = sums + float(cell["d"]) * thisrho
            d1 = c[:, None] * thisrho[None, :]
            d2 = np.log(thisrho)[None, :] - logn * (k - j + b)[:, None]
            sums = sums + np.sum(d1 * np.power(d2, a[:, None]), axis=0)
        vals[iii] = sums
    out[valid] = vals / nk
    return out


def _pfp(pvalues: np.ndarray, sides: int) -> np.ndarray:
    """RankProd uses ordinal p-value ranks, without BH monotonicity or capping."""
    result = np.full(pvalues.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(pvalues))
    order = valid[np.argsort(pvalues[valid], kind="stable")]
    result[order] = pvalues[order] * sides / np.arange(1, len(order) + 1)
    return result


def _rank_prod_py_core(
    data: np.ndarray, group_sizes: tuple[int, int] | None, method: str = "rank_sum"
) -> np.ndarray:
    """Return RS/RP, raw logFC, pval1, pval2, pfp1, pfp2 for each row.

    ``method='rank_sum'`` (default) reproduces RankProd's rank-sum statistics;
    ``method='rank_product'`` its rank-product statistics.  ``group_sizes=None``
    denotes one class; otherwise the two positive group sizes must cover all
    columns, ordered class 0 then class 1.  The first returned column is the
    statistic in the ``class1 > class2`` direction, matching the R wrapper
    (``RSs[, 2]`` / ``RPs[, 2]``); ``pval1``/``pfp1`` correspond to the
    ``class1 < class2`` direction.

    For ``rank_sum`` the statistic is the median of the mean *descending*
    ordinal ranks across pairings; for ``rank_product`` it is the median of
    the geometric mean of the ordinal ascending ranks across replicate
    dimensions (``exp(nanmean(log(ranks)))``, matching R's ``ProdFunc``).  The
    same ordinal ascending ranks are used in both directions; ties keep input
    order (never averaged).  Missing values and infinities are treated as R
    NA.  The returned fold change is computed before imputation and is
    consequently NA if a row has any NA.

    For ``rank_product`` the geometric-mean ranks are clipped at ``sides``
    (``ranks_out > sides`` set to ``sides``) before the p-values are computed;
    all ranks are bounded by ``sides`` in practice, so the clip only enforces
    the documented cap.  (R clips at the unadjusted row count instead, which
    is likewise a no-op.)  P-values use the exact ``rankprodbounds`` recursion
    with ``Delta='geometric'`` (square root of the upper and lower tails); the
    dice CDF is used for ``rank_sum``.  Both are exact at all replicate counts
    rather than R's time-dependent normal approximation for very large inputs.

    For two classes with at least two pairs, genes with fewer than
    floor(n_pairs/2) observed values in either group are excluded.  R's
    exact-CDF assignment can error or recycle p-values when such genes are
    present; here excluded rows correctly retain NA instead.  One-class
    all-missing rows likewise retain NA instead of triggering R's recycling.
    """
    method = str(method).lower()
    if method not in ("rank_sum", "rank_product"):
        raise ValueError("method must be 'rank_sum' or 'rank_product'")

    values = np.asarray(data, dtype=float)
    if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
        raise ValueError("data must be a nonempty two-dimensional matrix")
    values = values.copy()
    values[~np.isfinite(values)] = np.nan
    rows, columns = values.shape

    if group_sizes is None:
        nrep = columns
        first = values.copy()
        second = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fold = np.mean(values, axis=1)
        random_pairs = 1
    else:
        if (
            len(group_sizes) != 2
            or any(
                not isinstance(size, (int, np.integer))
                or isinstance(size, (bool, np.bool_))
                or size <= 0
                for size in group_sizes
            )
            or sum(group_sizes) != columns
        ):
            raise ValueError(
                "group_sizes must contain two positive sizes summing to the column count"
            )
        n1, n2 = group_sizes
        nrep = min(n1, n2)
        first = values[:, :n1].copy()
        second = values[:, n1:].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fold = np.mean(first, axis=1) - np.mean(second, axis=1)
        random_pairs = nrep * nrep
        if random_pairs % 2 == 0:
            random_pairs += 1

    bad = np.zeros(rows, dtype=bool)
    if random_pairs > 1:
        min_valid = nrep // 2
        count1 = np.sum(~np.isnan(first), axis=1)
        count2 = np.sum(~np.isnan(second), axis=1)
        bad = (count1 < min_valid) | (count2 < min_valid)
        nonzero = values[(~np.isnan(values)) & (values != 0)]
        detection_limit = np.min(nonzero) if nonzero.size else np.inf
        first[(count1 == 0) & (count2 > 0), :] = detection_limit
        second[(count2 == 0) & (count1 > 0), :] = detection_limit

    # NAreplace recomputes the pooled median after every replacement, first
    # within group 1 and then group 2; it is not a single group-wise median.
    for row in range(rows):
        groups = (first,) if second is None else (first, second)
        for group in groups:
            for col in np.flatnonzero(np.isnan(group[row])):
                pooled = (
                    first[row]
                    if second is None
                    else np.concatenate((first[row], second[row]))
                )
                observed = pooled[~np.isnan(pooled)]
                if observed.size:
                    group[row, col] = np.median(observed)

    # In R the first pairing is the original column order. Later pairings
    # independently sample sorted group values for each row and pairing.
    stat1 = np.full((random_pairs, rows), np.nan)
    stat2 = np.full((random_pairs, rows), np.nan)
    rng = np.random.default_rng(1337)
    if second is None:
        comparisons = first[np.newaxis, :, :]
    else:
        comparisons = np.full((random_pairs, rows, nrep), np.nan)
        comparisons[0] = first[:, :nrep] - second[:, :nrep]
        for row in range(rows):
            v1, v2 = np.sort(first[row]), np.sort(second[row])
            # R's sort drops missing values. All-missing rows are excluded
            # below; with only one pair there are no random pairings.
            v1, v2 = v1[~np.isnan(v1)], v2[~np.isnan(v2)]
            if len(v1) < nrep or len(v2) < nrep:
                continue
            for pair in range(1, random_pairs):
                comparisons[pair, row] = (
                    rng.permutation(v1)[:nrep] - rng.permutation(v2)[:nrep]
                )
    comparisons[~np.isfinite(comparisons)] = np.nan
    comparisons[:, bad, :] = np.nan
    for pair in range(random_pairs):
        for target, source in ((stat1, comparisons[pair]), (stat2, -comparisons[pair])):
            ranks = _ordinal_ranks(source)
            counts = np.sum(~np.isnan(ranks), axis=1)
            if method == "rank_sum":
                target[pair] = np.divide(
                    np.nansum(ranks, axis=1),
                    counts,
                    out=np.full(rows, np.nan),
                    where=counts > 0,
                )
            else:  # rank_product
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    log_ranks = np.log(ranks)
                log_sums = np.nansum(log_ranks, axis=1)
                target[pair] = np.exp(
                    np.divide(
                        log_sums, counts, out=np.full(rows, np.nan), where=counts > 0
                    )
                )

    # Avoid nanmedian's all-NA warnings, which are common in proteomics data.
    stat1_out = np.full(rows, np.nan)
    stat2_out = np.full(rows, np.nan)
    for row in range(rows):
        for target, source in ((stat1_out, stat1), (stat2_out, stat2)):
            valid = source[:, row][~np.isnan(source[:, row])]
            if valid.size:
                target[row] = np.median(valid)
    sides = rows - int(bad.sum())
    if method == "rank_product":
        # R clips geometric-mean ranks above the row count to it; clip at
        # `sides` instead (ranks are bounded by `sides` anyway, so this is a
        # documented no-op safety net).
        stat1_out = np.minimum(stat1_out, sides)
        stat2_out = np.minimum(stat2_out, sides)
        if sides >= 2:
            pval1 = _rankprodbounds(stat1_out**nrep, sides, nrep, "geometric")
            pval2 = _rankprodbounds(stat2_out**nrep, sides, nrep, "geometric")
        elif sides == 1:
            # With a single usable feature every rank is 1, hence the
            # null product is 1 with probability 1. RankProd itself fails
            # on this degenerate case due to dimension dropping in R.
            pval1 = np.where(np.isfinite(stat1_out), 1.0, np.nan)
            pval2 = np.where(np.isfinite(stat2_out), 1.0, np.nan)
        else:
            pval1 = np.full(rows, np.nan)
            pval2 = np.full(rows, np.nan)
    else:
        pval1 = np.array([_dice_sum_cdf(x * nrep, nrep, sides) for x in stat1_out])
        pval2 = np.array([_dice_sum_cdf(x * nrep, nrep, sides) for x in stat2_out])
    fold[bad] = np.nan
    return np.column_stack(
        (stat2_out, fold, pval1, pval2, _pfp(pval1, sides), _pfp(pval2, sides))
    )
