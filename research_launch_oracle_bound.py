"""Cash-flow dual for a fractional, fully clairvoyant historical relaxation.

Only the re-evaluated formula is a certificate. An optimizer proposes
weights and may fail, hit a resource limit or return a suboptimal answer.
None of those conditions can by itself rule out the target.
"""

from __future__ import annotations

import importlib
import math

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_oracle_market import delay
from research_launch_universe_features import DAY

LIMIT = 140000
INITIAL = 1000.0
GOAL = 1050.0


def bound(m, mode, f, z):
    require(
        f.shape == (DAY + 1,)
        and z.shape == m.sale.shape
        and np.isfinite(f).all()
        and np.isfinite(z).all()
        and (f[1:] <= f[:-1]).all()
        and f[-1] == 1
        and (z >= 0).all(),
        "invalid shadow prices",
    )
    wait = delay(mode)
    cap = m.buys(mode)[:-wait]
    effective = m.sale * (f[1:, None] - z)
    suffix = np.maximum.accumulate(effective[::-1], axis=0)[::-1]
    slack = np.maximum(0.0, m.acquired[:-wait] * suffix[wait:] - f[: -wait - 1, None])
    penalty = cap * slack
    compensate = m.sold * m.sale * z
    total = math.fsum(
        (
            INITIAL * float(f[0]),
            math.fsum(penalty[penalty > 0]),
            math.fsum(compensate[compensate > 0]),
        )
    )
    # Upward cushion. Exclusion is also checked with an independent,
    # outward-rounded calculation on the underlying pre-optimization bars.
    require(math.isfinite(total) and total >= INITIAL, "invalid upper bound")
    return total + max(0.0001, total * 1e-8)


def weights(m, mode):
    """Unconstrained reinvestment with cash released at the END of each sale."""
    f = np.ones(DAY + 1)
    wait = delay(mode)
    cap = m.buys(mode)
    best = np.zeros(cap.shape[1])
    for t in range(DAY - 1 - wait, -1, -1):
        s = t + wait
        best = np.maximum(best, m.sale[s] * f[s + 1])
        ratio = m.acquired[t] * best
        f[t] = max(f[t + 1], np.max(ratio, where=cap[t] > 0, initial=0.0))
    return f


def edges(m, mode):
    """Positive-return arcs suffice to propose weights. Resource cap is optional."""
    wait = delay(mode)
    cap = m.buys(mode)
    tail = np.maximum.accumulate(m.sale[::-1], axis=0)[::-1]
    mask = (m.acquired[:-wait] * tail[wait:] > 1.0) & (cap[:-wait] > 0)
    t, i = np.nonzero(mask)
    if not len(t) or len(t) > LIMIT:
        return None
    arcs = []
    total = 0
    for start in range(0, len(t), 500):
        sl = slice(start, start + 500)
        rates = m.acquired[t[sl], i[sl], None] * m.sale[:, i[sl]].T
        ix, s = np.nonzero(
            (rates > 1.0) & (np.arange(DAY)[None, :] >= t[sl, None] + wait)
        )
        total += len(ix)
        if total > LIMIT:
            return None
        arcs.append((ix + start, s, rates[ix, s]))
    buy, sell, r = [np.concatenate(col) for col in zip(*arcs, strict=True)]
    return t, i, buy, sell, r


def propose(m, mode):
    links = edges(m, mode)
    if links is None:
        return None
    t, i, b, s, r = links
    distinct, positions = np.unique(s * m.sale.shape[1] + i[b], return_inverse=True)
    ti, si = np.unravel_index(distinct, m.sale.shape)
    nf = DAY + 1
    nz = nf + len(t)
    width = nz + len(distinct)
    sparse = importlib.import_module("scipy.sparse")
    optimize = importlib.import_module("scipy.optimize")
    # Variables are F, a nonnegative per-entry slack and sale weights z.
    # For every arc r F[s+1] - F[t] - slack[t,i] - r z[s,i] <= 0.
    k = np.arange(len(r))
    j = np.arange(DAY)
    ones = np.ones(len(r))
    rows = np.concatenate((k, k, k, k, j + len(r), j + len(r)))
    cols = np.concatenate((s + 1, t[b], nf + b, nz + positions, j + 1, j))
    values = np.concatenate((r, -ones, -ones, -r, np.ones(DAY), -np.ones(DAY)))
    matrix = sparse.coo_matrix(
        (values, (rows, cols)), shape=(len(r) + DAY, width)
    ).tocsr()
    c = np.zeros(width)
    c[0] = INITIAL
    c[nf:nz] = m.buys(mode)[t, i]
    c[nz:] = (m.sold * m.sale)[ti, si]
    restrictions = [(1, None)] * DAY + [(1, 1)] + [(0, None)] * (width - nf)
    result = optimize.linprog(
        c,
        A_ub=matrix,
        b_ub=np.zeros(matrix.shape[0]),
        bounds=restrictions,
        method="highs",
        options={"maxiter": 20000},
    )
    if not result.success or result.x is None or not np.isfinite(result.x).all():
        return None
    f = np.maximum.accumulate(np.maximum(1.0, result.x[:nf])[::-1])[::-1].copy()
    f[-1] = 1.0
    z = np.zeros_like(m.sale)
    z[ti, si] = np.maximum(result.x[nz:], 0.0)
    return f, z


def certify(m, mode):
    one = np.ones(DAY + 1)
    zero = np.zeros_like(m.sale)
    best = (bound(m, mode, one, zero), one, zero)
    if best[0] < GOAL:
        return best
    f = weights(m, mode)
    v = bound(m, mode, f, zero)
    if v < best[0]:
        best = (v, f, zero)
    if best[0] >= GOAL:
        suggestion = propose(m, mode)
        if suggestion is not None:
            v = bound(m, mode, *suggestion)
            if v < best[0]:
                best = (v, *suggestion)
    return best
