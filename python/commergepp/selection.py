"""CoMMerge's selection on a keyframe affinity: which few pairs of A's and B's keyframes to use.

The affinity ``S`` (A's keyframes by row, B's by column) is any score between the two robots' keyframes,
computed by the host from what the robots sent.  CoMMerge then:

1. *sequential matching*: the connected components of ``S >= threshold`` whose bounding box
   covers at least ``min_area`` cells are the regions, scored by the mean of ``S`` over the box
   (:func:`regions`);
2. per region, its cells at or above the threshold (pairs of keyframes), scored pairwise by how
   well they agree in each robot's own frame -- the distances ``|‖p_a1 - p_a2‖ - ‖p_b1 - p_b2‖|``
   at most ``consistency``, weighted ``exp(-d)`` and by both pairs' affinity -- and the maximum
   edge-weight clique of them (:func:`mewc`) is what is registered (:func:`select`).  With
   ``rotation_gate: relative`` the relative rotations ``∠(R_a1ᵀ R_a2, R_b1ᵀ R_b2)`` must agree too,
   within ``rotation``, weighted ``exp(-θ / rotation)``.  That assumes both robots take the same
   path through the place: at a junction one turns and the other doesn't, and the region's pairs
   all fail it (the clique comes back empty).

Neither needs T_AB.  Commerge's minimum vertex cover, which thins a region's cells before the
clique, is left out: with small regions (a high threshold, a small ``min_area``) the clique takes
them all, and the cover can keep no pair at all.

Online, a region is only final once neither robot is still inside it (:meth:`Region.closed`):
its component cannot grow past the last row or column.  A place both robots keep sharing is then
one region, taken late and registered once; until a robot joins, ``join.max_span`` cuts its
pairs' affinities into tiles of that much of each robot's path (:func:`cuts`) and takes each tile's
regions once both robots have left it (:func:`tiled`; :func:`commergepp.merger.pair_regions`).  The
clique is solved by Gurobi (``solver: gurobi``, the default and the paper's) or HiGHS (``solver: highs``, SciPy's
``milp``, no licence): the same problem, linearised for HiGHS as in Commerge's ``commerge.solvers``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Set, Tuple

import numpy as np
from scipy.ndimage import find_objects, label

__all__ = ["SOLVERS", "Region", "check_solver", "cuts", "mewc", "regions", "select", "tiled"]

#: MEWC back ends: gurobi (default; gurobipy + a licence) | highs (SciPy >= 1.9, no licence)
SOLVERS = ("gurobi", "highs")

_env = None
#: Gurobi's threads per solve (``--cores``; 0: its own default, every CPU), read when the environment starts
threads = 0
#: the last :func:`mewc` solve: n, solver, status, time_limit_hit, runtime (s), gap; None when it needed none
last_solve = None


def check_solver(solver: str) -> None:
    """Raise a clear error now if ``solver`` is unknown or its back end can't be imported."""
    if solver not in SOLVERS:
        raise ValueError(f"commergepp: solver must be one of {SOLVERS}, got {solver!r}")
    try:
        if solver == "gurobi":
            import gurobipy  # noqa: F401
        else:
            from scipy.optimize import milp  # noqa: F401
    except ImportError as e:
        other = "highs" if solver == "gurobi" else "gurobi"
        need = 'pip install "commergepp[gurobi]" and a Gurobi licence' if solver == "gurobi" else "SciPy >= 1.9"
        raise ImportError(f"commergepp: solver '{solver}' needs {need} ({e}); or set commerge.solver: {other}") from e


def _model(name: str, time_limit: float):
    """A quiet Gurobi model; one environment for the process."""
    global _env
    import gurobipy as gp
    if _env is None:
        _env = gp.Env(empty=True)
        _env.setParam("OutputFlag", 0)
        if threads > 0:
            _env.setParam("Threads", threads)
        _env.start()
    m = gp.Model(name, env=_env)
    if time_limit > 0:
        m.Params.TimeLimit = time_limit
    return m


@dataclass(frozen=True)
class Region:
    """A sequential match: affinity rows ``a0:a1`` (A's keyframes) by columns ``b0:b1`` (B's)."""

    a0: int
    a1: int
    b0: int
    b1: int
    mean: float                         # S over the box

    @property
    def area(self) -> int:
        return (self.a1 - self.a0) * (self.b1 - self.b0)

    def closed(self, n_a: int, n_b: int) -> bool:
        """Neither robot is in it any more: it touches neither the last row nor the last column."""
        return self.a1 < n_a and self.b1 < n_b


def regions(S: np.ndarray, threshold: float, min_area: int) -> List[Region]:
    """CoMMerge's sequential matching on ``S``, best mean first.  Components are 8-connected: at
    keyframe spacing a revisit is a thin diagonal band, which 4-connectivity would cut per cell."""
    if S.size == 0:
        return []
    lab, _ = label(S >= threshold, structure=np.ones((3, 3), dtype=bool))
    out = []
    for sl in find_objects(lab):
        if sl is None:
            continue
        r = Region(sl[0].start, sl[0].stop, sl[1].start, sl[1].stop, float(S[sl].mean()))
        if r.area >= min_area:
            out.append(r)
    return sorted(out, key=lambda r: -r.mean)


def cuts(X: np.ndarray, span: float) -> List[Tuple[int, int]]:
    """A robot's keyframe poses ``X`` (n x 4 x 4, in order) cut every ``span`` m of the path they trace:
    the ``(start, stop)`` index ranges, each under ``span`` m end to end.  The poses are the robot's own,
    fixed once sent, so the cuts don't move as keyframes come in."""
    if not len(X):
        return []
    L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X[:, :3, 3], axis=0), axis=1))]
    edges = [0, *(np.flatnonzero(np.diff(np.floor(L / span))) + 1).tolist(), len(X)]
    return list(zip(edges[:-1], edges[1:]))


def tiled(S: np.ndarray, threshold: float, min_area: int, rows: Sequence[Tuple[int, int]],
          cols: Sequence[Tuple[int, int]], final: bool = False) -> List[Region]:
    """:func:`regions` per tile of ``S`` -- its rows cut at ``rows``, its columns at ``cols``
    (:func:`cuts`) -- best mean first: of the tiles both robots have left (a keyframe past the tile in
    each), or of every tile if ``final``.  A place both robots keep sharing is then a region per tile,
    each taken as they go, instead of one region taken once they both leave it."""
    out = []
    for a0, a1 in rows:
        for b0, b1 in cols:
            if final or (a1 < S.shape[0] and b1 < S.shape[1]):
                out += [Region(r.a0 + a0, r.a1 + a0, r.b0 + b0, r.b1 + b0, r.mean)
                        for r in regions(S[a0:a1, b0:b1], threshold, min_area)]
    return sorted(out, key=lambda r: -r.mean)


def mewc(M: np.ndarray, time_limit: float = 0.0, solver: str = "gurobi") -> List[int]:
    """The maximum edge-weight clique of ``M`` (upper triangle; 0: not adjacent), by ``solver``."""
    global last_solve
    last_solve = None
    n = len(M)
    if n <= 1:
        return list(range(n))
    check_solver(solver)
    U = np.triu(M, 1)
    if solver == "highs":
        return _mewc_highs(U, time_limit)
    from gurobipy import GRB, quicksum
    m = _model("MEWC", time_limit)
    x = m.addVars(n, vtype=GRB.BINARY)
    m.setObjective(quicksum(float(U[i, j]) * x[i] * x[j] for i, j in np.argwhere(U > 0)), GRB.MAXIMIZE)
    for i, j in np.argwhere(np.triu(U == 0, 1)):
        m.addConstr(x[int(i)] + x[int(j)] <= 1)
    m.optimize()
    last_solve = dict(n=n, solver="gurobi", status=int(m.Status), time_limit_hit=m.Status == GRB.TIME_LIMIT,
                      runtime=float(m.Runtime), gap=float(m.MIPGap) if m.SolCount else float("nan"))
    return [i for i in range(n) if x[i].X > 0.5]


def _mewc_highs(U: np.ndarray, time_limit: float) -> List[int]:
    """:func:`mewc` as a MILP for SciPy's HiGHS (Commerge's ``commerge.solvers`` formulation): y_ij <= x_i,
    y_ij <= x_j per weighted pair (y_ij = x_i x_j at the optimum, the weights being positive), x_i + x_j <= 1
    per non-adjacent pair; maximise sum U_ij y_ij."""
    import time
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    global last_solve
    n = len(U)
    E, Z = np.argwhere(U > 0), np.argwhere(np.triu(U == 0, 1))
    m = len(E)
    c = np.r_[np.zeros(n), -U[E[:, 0], E[:, 1]]]          # variables x (n), then y (m); minimise -weight
    k = np.arange(m)
    rows = np.r_[2 * k, 2 * k, 2 * k + 1, 2 * k + 1, 2 * m + np.repeat(np.arange(len(Z)), 2)]
    cols = np.r_[n + k, E[:, 0], n + k, E[:, 1], Z.ravel()]
    vals = np.r_[np.ones(m), -np.ones(m), np.ones(m), -np.ones(m), np.ones(2 * len(Z))]
    A = coo_matrix((vals, (rows, cols)), shape=(2 * m + len(Z), n + m)).tocsr()
    opts = {"disp": False, "mip_rel_gap": 1e-4}           # Gurobi's default MIPGap
    if time_limit > 0:
        opts["time_limit"] = time_limit
    t = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A, -np.inf, np.r_[np.zeros(2 * m), np.ones(len(Z))]),
               integrality=np.r_[np.ones(n), np.zeros(m)], bounds=Bounds(0, 1), options=opts)
    gap = getattr(res, "mip_gap", float("nan"))
    last_solve = dict(n=n, solver="highs", status=int(res.status), time_limit_hit=res.status == 1,
                      runtime=time.perf_counter() - t, gap=float(gap) if gap is not None else float("nan"))
    return [] if res.x is None else [i for i in range(n) if res.x[i] > 0.5]


def select(S: np.ndarray, edges: Sequence[Tuple[int, int]], X_a: np.ndarray, X_b: np.ndarray,
           consistency: float, rotation: float, time_limit: float = 0.0,
           max_edges: int = 0, gate: str = "none", solver: str = "gurobi") -> List[Tuple[int, int]]:
    """The ``(row, column)`` pairs worth registering among ``edges``, a region's cells at or above
    the threshold: :func:`mewc` over their agreement in distance (m, ``consistency``) and, with
    ``gate`` relative, in relative rotation (rad, ``rotation``; none: not at all).  ``X_a`` (rows,
    4, 4) and ``X_b`` (columns, 4, 4) are the keyframes' poses, each in its own robot's frame.  At
    most ``max_edges`` (0: all) of them, the highest affinity first, go to MEWC: its constraints
    grow with their square.  ``solver``: :func:`mewc`'s back end."""
    kept = np.array(edges, dtype=np.int64).reshape(-1, 2)
    if len(kept) == 0:
        return []
    if max_edges and len(kept) > max_edges:
        kept = kept[np.argsort(-S[kept[:, 0], kept[:, 1]], kind="stable")[:max_edges]]
    xa, xb = X_a[kept[:, 0]], X_b[kept[:, 1]]
    d = np.abs(np.linalg.norm(xa[:, None, :3, 3] - xa[None, :, :3, 3], axis=-1)
               - np.linalg.norm(xb[:, None, :3, 3] - xb[None, :, :3, 3], axis=-1))
    th = np.zeros_like(d)
    if gate == "relative":
        # R_a1^T R_a2 against R_b1^T R_b2, as the angle of (R_a1^T R_a2)^T R_b1^T R_b2
        Ra, Rb = xa[:, :3, :3], xb[:, :3, :3]
        rel_a = np.einsum("iba,jbc->ijac", Ra, Ra)
        rel_b = np.einsum("iba,jbc->ijac", Rb, Rb)
        tr = np.einsum("ijba,ijbc->ijac", rel_a, rel_b).trace(axis1=-2, axis2=-1)
        th = np.arccos(np.clip((tr - 1) / 2, -1.0, 1.0))
    C = np.triu(np.where((d <= consistency) & (th <= rotation), np.exp(-d) * np.exp(-th / rotation), 0.0), 1)
    s = S[kept[:, 0], kept[:, 1]]
    return [tuple(map(int, kept[i])) for i in mewc(s[:, None] * C * s[None], time_limit, solver)]
