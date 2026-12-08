"""Commerge++ online: CoMMerge's regions taken as the robots go, each registered once, its hypothesis with a
scaled covariance, PCM until a robot joins, then one anchor pose graph (:class:`commergepp.graph.MultiGraph`).

:class:`OnlineMerger` holds every pair's affinity (:class:`Pair`) and the graph; the caller feeds it

* keyframes with their own closures (:meth:`OnlineMerger.keyframe`), into the pose graph, and
* affinity scores, one row or column per keyframe (:meth:`OnlineMerger.observe`, or the host's own
  bookkeeping through :meth:`OnlineMerger._grow`),

then :meth:`OnlineMerger.step` per batch and :meth:`OnlineMerger.finish` at the end.  What it cannot do on
its own is register two submaps: that is :meth:`OnlineMerger._register`, given as ``register`` --
``register(ra, SA, rb, SB, a0, b0) -> (T, score, corr)`` with ``p_a = T @ p_b`` between the stacked
keyframes ``SA`` of robot ``ra`` (anchored at ``a0``) and ``SB`` of ``rb`` (at ``b0``), ``score`` the fit
and ``corr`` the inlier pairs (``dict(pb, qa, ka, kb)``, for ``anchor_cov`` / ``cellwise``; ``None``
without) -- or overridden by a subclass, the host's server, which registers on its own data.

A subclass may also override :meth:`_asked` (scans asked of the robots so far) and :meth:`_merge_record`
(what a join notes)."""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import gtsam
import numpy as np

from commergepp import selection as commerge
from commergepp.config import CommergeppConfig
from commergepp.covariance import _kabsch, hessian_cov
from commergepp.graph import MultiGraph
from commergepp.hypothesis import Cross, _chi2, agrees, consistent, fit, max_clique, span

__all__ = ["OnlineMerger", "Pair", "Robot", "pair_regions"]

inv = np.linalg.inv


class Robot:
    """What the merger holds of one robot: its keyframes' poses as sent (own frame) and their order in
    its pairs' affinities.  A host's own per-robot record works too, if it has ``X`` and ``keys``."""

    def __init__(self) -> None:
        self.X: Dict[int, np.ndarray] = {}
        self.keys: List[int] = []


class _NoTimers:
    @contextmanager
    def __call__(self, name: str):
        yield

def pair_regions(m, p: Tuple[str, str], aff: np.ndarray, final: bool) -> List[commerge.Region]:
    """Pair ``p``'s CoMMerge regions on its affinity ``aff``, best mean first, that are ready: the
    closed ones (:meth:`commerge.Region.closed`), or -- under ``join.max_span``, until both robots
    have joined -- those of the tiles both robots have left (:func:`commerge.tiled`), for hypotheses
    spread along a place the two keep sharing; every one if ``final``.  Once both are in, a hypothesis
    is one more constraint, and a whole region gives it.  ``m``: an :class:`OnlineMerger`, or any record
    with its ``cc``, ``jc``, ``graph`` and ``side``."""
    cc, tile = m.cc, m.jc.max_span
    if not tile or set(p) <= m.graph.joined:
        return [g for g in commerge.regions(aff, cc.threshold, cc.min_area) if final or g.closed(*aff.shape)]
    rows, cols = (commerge.cuts(np.array([m.side[r].X[k] for k in m.side[r].keys[:n]]).reshape(-1, 4, 4), tile)
                  for r, n in zip(p, aff.shape))
    return commerge.tiled(aff, cc.threshold, cc.min_area, rows, cols, final)


class Pair:
    """Two robots at the server, ``r`` (rows) before ``s`` (columns) in the robots' order: their
    affinity, the regions taken of it, and the PCM graph over their hypotheses until both join."""

    def __init__(self, r: str, s: str) -> None:
        self.r, self.s = r, s
        self.aff = np.zeros((0, 0))                     # a buffer, doubled when full
        self.n = (0, 0)                                 # rows and columns filled
        self.taken: Set[commerge.Region] = set()
        self.pool: List[Cross] = []                     # hypotheses waiting for a merge
        self.adj: Dict[int, Set[int]] = {}              # PCM graph over pool

    @property
    def view(self) -> np.ndarray:
        return self.aff[:self.n[0], :self.n[1]]

    def scores(self, normalize: str, min_entries: int) -> np.ndarray:
        """What CoMMerge thresholds: the affinity itself (``normalize: none``), or (``z``) each cell's
        mean of its row z-score and column z-score over the pair's current affinity; a row or column
        with fewer than ``min_entries`` entries scores -10 (never selected).  Cached per size."""
        if normalize == "none":
            return self.view
        if getattr(self, "_z_n", None) == self.n:
            return self._z
        S = self.view
        Z = np.full(S.shape, -10.0)
        if S.size:
            zr = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
            zc = (S - S.mean(0, keepdims=True)) / (S.std(0, keepdims=True) + 1e-9)
            Z = (zr + zc) / 2
            if S.shape[1] < min_entries:
                Z[:] = -10.0
            if S.shape[0] < min_entries:
                Z[:] = -10.0
        self._z, self._z_n = Z, self.n
        return Z



def _room(buf: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """``buf``, or a copy at least twice as big along each axis that is short, holding ``rows`` x
    ``cols``."""
    if rows <= buf.shape[0] and cols <= buf.shape[1]:
        return buf
    out = np.zeros((max(rows, 2 * buf.shape[0]) if rows > buf.shape[0] else buf.shape[0],
                    max(cols, 2 * buf.shape[1]) if cols > buf.shape[1] else buf.shape[1]))
    out[:buf.shape[0], :buf.shape[1]] = buf
    return out


class OnlineMerger:
    """Robots ``names`` (the first one's frame is the map), ``cfg`` a :class:`commergepp.config.CommergeppConfig`
    (``select`` commerge for CoMMerge's regions; all: the caller hands in verified matches, :meth:`_take`).
    ``register``: see the module."""

    def __init__(self, names: Sequence[str], cfg: Optional[CommergeppConfig] = None,
                 register: Optional[Callable] = None, sides: Optional[Dict[str, Robot]] = None) -> None:
        cp = cfg if cfg is not None else CommergeppConfig()
        self.jc, self.vc = cp.join, cp.verify
        self.cc = cp.commerge if cp.select == "commerge" else None
        if self.cc is not None:
            commerge.check_solver(self.cc.solver)       # fail now, not at the first region
        bc = cp.backend
        self.names = "".join(names)
        self.side = sides if sides is not None else {r: Robot() for r in self.names}
        self.pairs = {(r, s): Pair(r, s) for i, r in enumerate(self.names) for s in self.names[i + 1:]}
        self.register = register
        self.S = np.diag(np.r_[[bc.cross_rot] * 3, [bc.cross_trans] * 3] ** 2)  # per match
        self.log: List[Cross] = []                      # every verified cross match
        self.hyp: List[Cross] = []                      # those at or above the threshold
        self._stale = False                             # accepted since the timeline's last entry
        # below verify.threshold a match's sigmas grow by threshold / score; CoMMerge's fit is on another scale
        self.graph = MultiGraph(bc, 0.0 if self.cc is not None else self.vc.threshold, reference=self.names[0])
        self.merges: Dict[str, dict] = {}               # robot -> its merge: when, after what, on what
        self.timeline: List[Tuple[float, int, Dict[str, np.ndarray]]] = []   # (now, accepted, T per robot)
        self.track: List[Tuple[float, str, int, np.ndarray]] = []   # (now, robot, keyframe, it in A's frame)
        self.now = 0.0
        self.regions: List[dict] = []                   # per region verified: what it gave
        self._looked = 0                                # keyframes at the last look for regions
        self.timers = _NoTimers()                       # per component (a host may set its own)

    # ---------------------------------------------------------------- feeding it

    def keyframe(self, r: str, k: int, T_ws: np.ndarray, loops: Sequence[Tuple[int, np.ndarray]] = ()) -> int:
        """Robot ``r``'s new keyframe ``k`` at ``T_ws`` (its own frame) with its own closures ``(match, T)``
        into the pose graph; how many closures it skipped (to a keyframe the graph never got)."""
        with self.timers("backend.add"):
            return self.graph.add(r, k, T_ws, loops)

    def observe(self, r: str, k: int, T_ws: np.ndarray, scores: Dict[str, np.ndarray]) -> None:
        """Robot ``r``'s keyframe ``k`` (pose ``T_ws``, own frame) against each other robot ``o``'s keyframes
        so far: ``scores[o]``, one per keyframe of ``o`` in the order observed -- one more row or column of
        their pair's affinity."""
        side = self.side[r]
        side.X[k] = np.asarray(T_ws, dtype=np.float64)
        for o in self.names:
            if o != r:
                self._grow(r, o, k, np.asarray(scores[o], dtype=np.float64))
        side.keys.append(k)
        self._tracked(r, k)

    # ---------------------------------------------------------------- hooks

    def _register(self, pair: Pair, SA: List[int], SB: List[int], a0: int, b0: int) -> Tuple[Cross, Tuple[int, int]]:
        """``pair.r``'s keyframes ``SA`` against ``pair.s``'s ``SB``, at ``a0`` / ``b0``: a :class:`Cross` and the
        two submaps' sizes (here: keyframes), by ``register``."""
        if self.register is None:
            raise NotImplementedError("OnlineMerger needs register=... or a subclass's _register")
        R, C = self.side[pair.r], self.side[pair.s]
        SA, SB = sorted(set(SA)), sorted(set(SB))
        T, f, corr = self.register(pair.r, SA, pair.s, SB, a0, b0)
        c = Cross(a0, b0, float(f), np.asarray(T, dtype=np.float64), R.X[a0], C.X[b0], ra=pair.r, rb=pair.s)
        if corr is not None:
            c.corr = corr
        return c, (len(SA), len(SB))

    def _asked(self) -> int:
        """Scans asked of the robots so far, for each region's record."""
        return 0

    def _merge_record(self, pair: Pair, new: str, clique: List[Cross]) -> dict:
        """What robot ``new``'s join notes."""
        return dict(now=self.now, to=pair.r if new == pair.s else pair.s, clique=clique, span=span(clique))

    # ---------------------------------------------------------------- results

    @property
    def T_of(self) -> Dict[str, Optional[np.ndarray]]:
        return {r: self.T(r) for r in self.names}

    def T(self, r: str) -> Optional[np.ndarray]:
        """Robot ``r``'s frame -> A's (its anchor), ``None`` until it joins."""
        return self.graph.T(r)

    @property
    def threshold(self) -> float:
        """The score a verified pair needs to be a hypothesis: ``verify.threshold`` (the host's match
        score), or under CoMMerge ``commerge.fit`` (the host's registration fit, scored
        as ``commerge.fit_score`` says)."""
        return self.vc.threshold if self.cc is None else self.cc.fit

    @property
    def accepted(self) -> List[Cross]:
        return [c for c in self.hyp if c.accepted]


    @property
    def estimate(self) -> Dict[Tuple[str, int], np.ndarray]:
        """Pose per (robot, keyframe), for a viewer: the pose graph's, in A's frame once the robot
        joined, in its own before."""
        return self.graph.estimate

    def step(self) -> None:
        """After a batch of keyframes: CoMMerge's closed regions, every ``commerge.every``
        keyframes (labelling the affinities is the cost), then one pose-graph update."""
        with self.timers("server"):
            n = sum(len(side.keys) for side in self.side.values())
            if self.cc is not None and n - self._looked >= self.cc.every:
                self._looked = n
                self._select(final=False)
            self._optimize()

    def finish(self) -> None:
        """Every run is over: every region is closed."""
        with self.timers("server"):
            self._select(final=True)
            self._optimize()

    # ------------------------------------------------------------------

    def _cross(self, r: str, k: int, o: str, j: int, score: float, T: np.ndarray) -> Cross:
        """A cross match ``p_r = T p_o`` between ``r``'s keyframe ``k`` and ``o``'s ``j``, oriented
        as their pair (the earlier robot first)."""
        if (r, o) in self.pairs:
            return Cross(k, j, score, T, self.side[r].X[k], self.side[o].X[j], ra=r, rb=o)
        return Cross(j, k, score, inv(T), self.side[o].X[j], self.side[r].X[k], ra=o, rb=r)

    def _grow(self, r: str, o: str, k: int, scores: np.ndarray) -> None:
        """Robot ``r``'s keyframe ``k`` against robot ``o``'s so far: one more row or column of their
        pair's affinity."""
        pair = self.pairs[(r, o)] if (r, o) in self.pairs else self.pairs[(o, r)]
        n, m = pair.n
        if pair.r == r:
            pair.aff = _room(pair.aff, n + 1, m)
            pair.aff[n, :m] = scores
            pair.n = (n + 1, m)
        else:
            pair.aff = _room(pair.aff, n, m + 1)
            pair.aff[:n, m] = scores
            pair.n = (n, m + 1)

    def _tracked(self, r: str, k: int) -> None:
        if r != "a" and r in self.graph.joined:
            self.track.append((self.now, r, k, self.graph.pose((r, k))))

    def _region(self, pair: Pair, reg: commerge.Region) -> None:
        """One region of ``pair``'s affinity: CoMMerge's pairs of it and their registration, into
        the graph as one update.  By default the pairs' keyframes are stacked into one submap per
        robot, anchored at the best pair, and registered once (:meth:`_register`): one hypothesis.
        With ``commerge.pairwise`` every cell is registered on its own, and the clique is over their
        poses instead (PCM): every pair in it is a hypothesis."""
        cc, tm = self.cc, self.timers
        R, C = self.side[pair.r], self.side[pair.s]
        with tm("commerge.label"):
            aff = pair.scores(cc.normalize, cc.min_entries)
        ii, jj = np.nonzero(aff[reg.a0:reg.a1, reg.b0:reg.b1] >= cc.threshold)
        cells = list(zip((ii + reg.a0).tolist(), (jj + reg.b0).tolist()))
        n = self._asked()
        hyp: List[Cross] = []
        commerge.last_solve = None
        if cc.pairwise:
            picked, note = self._pairwise(pair, cells)
            hyp = [c for c in picked if c.score >= self.threshold]
        else:
            X_r = np.array([R.X[k] for k in R.keys[:aff.shape[0]]])
            X_c = np.array([C.X[k] for k in C.keys[:aff.shape[1]]])
            with tm("commerge.mewc"):
                picked = commerge.select(aff, cells, X_r, X_c, cc.consistency, math.radians(cc.rotation),
                                         cc.time_limit, cc.max_edges, cc.rotation_gate, cc.solver)
            note = "0 keyframes"
            if picked:
                i0, j0 = max(picked, key=lambda e: aff[e])
                c, sizes = self._register(pair, [R.keys[i] for i, _ in picked], [C.keys[j] for _, j in picked],
                                          R.keys[i0], C.keys[j0])
                note = "submaps {} + {} keyframes, {} / {} keypoints, fit {:.2f}".format(
                    len({i for i, _ in picked}), len({j for _, j in picked}), *sizes, c.score)
                self.log.append(c)
                hyp = [c] if c.score >= self.threshold else []
                if hyp and cc.anchor_cov and len(c.corr["pb"]) >= 6:   # scaled covariance: one factor, Hessian noise
                    Ti = c.corr
                    c.cov = cc.anchor_cov_scale * hessian_cov(Ti["pb"], np.linalg.norm(Ti["pb"] @ c.T[:3, :3].T + c.T[:3, 3] - Ti["qa"], axis=1))
                    if cc.anchor_neff_voxel > 0:        # Sigma_H x n_corr / n_eff, n_eff = occupied voxels of the
                        n = len(Ti["qa"])               # A-side inlier points; n_eff < 6 -> the default cross sigmas
                        c.n_corr = n
                        c.n_eff = len(np.unique(np.floor(Ti["qa"] / cc.anchor_neff_voxel).astype(np.int64), axis=0))
                        c.cov = c.cov * (n / c.n_eff) if c.n_eff >= 6 else None
                if hyp and cc.split >= 0:
                    self._split(c, [(R.keys[i], C.keys[j]) for i, j in picked], R, C)
        solve = commerge.last_solve
        if solve is not None:                           # every MEWC solve's size and time
            print(f"mewc region {len(self.regions)} ({pair.r.upper()}x{pair.s.upper()}): n {solve['n']} cells, "
                  f"{solve['runtime']:.2f} s, status {solve['status']}, picked {len(picked)}", flush=True)
        if solve is not None and solve["time_limit_hit"]:
            print(f"region {len(self.regions)} ({pair.r.upper()}x{pair.s.upper()}): MEWC hit the "
                  f"{cc.time_limit:g} s time limit (n {solve['n']}, gap {solve['gap']:.3g}) at {self.now:.1f} s",
                  flush=True)
        for c in hyp:
            self._hypothesis(c)
        self._optimize()
        self.regions.append(dict(now=self.now, pair=(pair.r, pair.s), region=reg, mewc=solve,
                                 rows=(R.keys[reg.a0], R.keys[reg.a1 - 1]), cols=(C.keys[reg.b0], C.keys[reg.b1 - 1]),
                                 pairs=len(picked), asked=self._asked() - n, hyp=hyp,
                                 T={r: self.T(r) for r in self.names[1:]}, note=note))

    def _split(self, c: Cross, cells: List[Tuple[int, int]], R: "Robot", C: "Robot") -> None:
        """clique-split (``commerge.split``): ``c``'s one registration as one factor per clique cell
        ``(a_i, b_j)`` (keyframe keys), ``T_ij = X_ai^-1 H X_bj`` with ``H = c.H`` (``rb`` -> ``ra``) and the
        robots' own poses as sent -- no more registration.  At most ``split`` cells (0: all), the anchor
        cell first, then farthest-point by the two keyframes' positions.  Stored on ``c`` as
        ``c.split`` (Crosses, ``c``'s score) and ``c.split_scale`` (sigma factor); the graph puts these in
        where it would put ``c``."""
        cc = self.cc
        cells = list(dict.fromkeys(cells))
        if (c.a, c.b) in cells:
            cells.remove((c.a, c.b))
        cells = [(c.a, c.b)] + cells
        if cc.split and len(cells) > cc.split:
            P = np.array([np.r_[R.X[a][:3, 3], C.X[b][:3, 3]] for a, b in cells])
            pick, d = [0], np.linalg.norm(P - P[0], axis=1)
            while len(pick) < cc.split:
                k = int(np.argmax(d))
                pick.append(k)
                d = np.minimum(d, np.linalg.norm(P - P[k], axis=1))
            cells = [cells[k] for k in sorted(pick)]
        H = c.H
        c.split = [Cross(a, b, c.score, inv(R.X[a]) @ H @ C.X[b], R.X[a], C.X[b], ra=c.ra, rb=c.rb) for a, b in cells]
        c.split_scale = math.sqrt(len(cells)) if cc.split_info == "clique" else 1.0
        if cc.cellwise and getattr(c, "corr", None) is not None:
            self._cellwise(c, R, C)

    def _cellwise(self, c: Cross, R: "Robot", C: "Robot") -> None:
        """cell-wise split: each of ``c.split``'s cells re-estimated from ``c``'s own inlier correspondences whose
        source keyframes are the cell's (pooled over up to ``cell_window`` picked keyframes either side until
        ``cell_min``): Kabsch, one trim at 3x the median residual, then ``T_ij = X_ai^-1 X_a0 T* X_b0^-1 X_bj``.
        Each estimated cell's noise: :func:`hessian_cov` of its own pairs.  Rigid ``T_ij`` (the clique-split one, default
        sigmas) when the points are degenerate or ``T*`` lies more than 5 deg / 2 m from ``c.T``; the cell dropped when
        short of ``cell_min``; every cell short: the anchor cell, rigid."""
        cc, k = self.cc, c.corr
        pb, qa, ka, kb = k["pb"], k["qa"], k["ka"], k["kb"]
        A, B = sorted({d.a for d in c.split}), sorted({d.b for d in c.split})
        Xa0i, Xb0 = inv(c.X_a), c.X_b
        out, st = [], dict(kept=0, pooled=0, rigid=0, dropped=0)
        for d in c.split:
            ia, ib = A.index(d.a), B.index(d.b)
            for w in range(cc.cell_window + 1):
                sel = np.isin(ka, A[max(0, ia - w):ia + w + 1]) & np.isin(kb, B[max(0, ib - w):ib + w + 1])
                if sel.sum() >= cc.cell_min:
                    break
            n = int(sel.sum())
            if n < cc.cell_min:
                st["dropped"] += 1
                continue
            st["pooled"] += w > 0
            Pu, Qu = pb[sel], qa[sel]
            T, res = _kabsch(Pu, Qu)
            keep = res <= 3 * np.median(res)
            if keep.sum() >= cc.cell_min:
                Pu, Qu = Pu[keep], Qu[keep]
                T, res = _kabsch(Pu, Qu)
            E = inv(c.T) @ T
            ang = math.degrees(float(np.linalg.norm(gtsam.Rot3.Logmap(gtsam.Rot3(E[:3, :3])))))
            off = float(np.linalg.norm((T[:3, :3] - c.T[:3, :3]) @ Pu.mean(0) + T[:3, 3] - c.T[:3, 3]))
            ev = np.linalg.eigvalsh(np.cov((Pu - Pu.mean(0)).T))
            if ev[0] < 1e-3 * ev[-1] or ang > 5.0 or off > 2.0:
                st["rigid"] += 1                        # the clique-split T_ij, default sigmas
            else:
                st["kept"] += 1
                d.T = inv(d.X_a) @ c.X_a @ T @ inv(Xb0) @ d.X_b
                Pj = (Pu - (inv(Xb0) @ d.X_b)[:3, 3]) @ (inv(Xb0) @ d.X_b)[:3, :3]    # the cell's B points, in b_j's frame
                d.cov = hessian_cov(Pj, res)
            out.append(d)
        if not out:                                     # every cell short: the region's anchor factor, as Ours
            out = [d for d in c.split if (d.a, d.b) == (c.a, c.b)]
        c.split = out
        print(f"cellwise {c.ra.upper()}{c.a}-{c.rb.upper()}{c.b}: {len(k['pb'])} inlier pairs, cells kept {st['kept']} "
              f"(pooled {st['pooled']}), rigid {st['rigid']}, dropped {st['dropped']} -> {len(out)} factors", flush=True)

    def _pairwise(self, pair: Pair, cells: List[Tuple[int, int]]) -> Tuple[List[Cross], str]:
        """``commerge.pairwise``: each cell (the highest affinity first, ``commerge.max_edges`` of
        them) registered on its own -- each side its keyframe and the ones either side of it --
        those fitting at ``commerge.fit`` weighted by affinity x fit, and the maximum edge-weight
        clique of the pairwise-consistent ones (PCM, ``join.pcm_chi2``)."""
        cc, aff = self.cc, pair.view
        R, C = self.side[pair.r], self.side[pair.s]
        if cc.max_edges and len(cells) > cc.max_edges:
            cells = sorted(cells, key=lambda e: -aff[e])[:cc.max_edges]
        nodes = []
        for i, j in cells:
            c, _ = self._register(pair, R.keys[max(0, i - 1):i + 2], C.keys[max(0, j - 1):j + 2],
                                  R.keys[i], C.keys[j])
            self.log.append(c)
            if c.score >= self.threshold:
                nodes.append((c, aff[i, j] * c.score))
        if not nodes:
            return [], f"{len(cells)} cells registered, none fit"
        w = np.array([x for _, x in nodes])
        M = np.zeros((len(nodes), len(nodes)))
        with self.timers("join.pcm"):
            for x in range(len(nodes)):
                for y in range(x + 1, len(nodes)):
                    M[x, y] = float(consistent(nodes[x][0], nodes[y][0], self.S, self.jc.pcm_chi2))
        with self.timers("commerge.mewc"):
            sel = commerge.mewc(w[:, None] * M * w[None], cc.time_limit, cc.solver)
        return [nodes[k][0] for k in sel], f"{len(cells)} cells registered, {len(nodes)} fit, {len(sel)} in the clique"

    def _agrees(self, c: Cross) -> bool:
        """``c``'s match against the graph's poses of its two keyframes, chi^2 in ``rb``'s keyframe frame,
        at ``join.graph_chi2``: the graph's own drift counts against the match too."""
        with self.timers("join.gate"):
            P = inv(self.graph.pose((c.ra, c.a))) @ self.graph.pose((c.rb, c.b))
            return _chi2(gtsam.Pose3.Logmap(gtsam.Pose3(inv(c.T) @ P)), self.S) <= self.jc.graph_chi2

    def _take(self, out: List[Cross]) -> List[Cross]:
        self.log += out
        for c in out:
            if c.score >= self.vc.threshold:
                self._hypothesis(c)
        return out

    def _hypothesis(self, c: Cross) -> None:
        """``c`` against the graph if both its robots joined, else into its pair's PCM graph --
        whose clique, once ``join.min_clique`` strong over ``join.min_span`` m, joins the robot
        that is out to the one that is in."""
        self.hyp.append(c)
        joined = self.graph.joined
        if c.ra in joined and c.rb in joined:            # both in: it joins if it agrees
            c.accepted = self._agrees(c)
            if c.accepted:
                with self.timers("backend.add"):
                    self.graph.cross(c)
                self._stale = True
            return
        pair = self.pairs[(c.ra, c.rb)]
        i = len(pair.pool)
        pair.pool.append(c)
        with self.timers("join.pcm"):
            pair.adj[i] = {k for k in pair.adj if consistent(c, pair.pool[k], self.S, self.jc.pcm_chi2)}
            for k in pair.adj[i]:
                pair.adj[k].add(i)
        with self.timers("join.clique"):
            self._merge()

    def _merge(self) -> None:
        """Every pair with one robot in and one out whose PCM clique is ready: the one out joins,
        and so on until none is -- a robot joining can ready another's pair."""
        cfg = self.jc
        while True:
            for pair in self.pairs.values():
                inside = [r in self.graph.joined for r in (pair.r, pair.s)]
                if inside.count(True) != 1 or len(pair.pool) < cfg.min_clique:
                    continue
                clique = [pair.pool[k] for k in max_clique(pair.adj)]
                if len(clique) >= cfg.min_clique and span(clique) >= cfg.min_span:
                    self._join(pair, clique)
                    break
            else:
                return

    def _join(self, pair: Pair, clique: List[Cross]) -> None:
        """The robot of ``pair`` that is out into A's frame on ``clique``, with its pair's waiting
        hypotheses that agree with the fit; then every other pair's waiting hypotheses between two
        joined robots, gated against the graph."""
        with self.timers("join.fit"):
            self._join_(pair, clique)

    def _join_(self, pair: Pair, clique: List[Cross]) -> None:
        tm = self.timers
        H = fit(clique, self.S)                           # pair.s -> pair.r
        new, T = ((pair.s, self.T(pair.r) @ H) if pair.r in self.graph.joined
                  else (pair.r, self.T(pair.s) @ inv(H)))
        for d in clique:
            d.accepted = True
        for d in pair.pool:                               # earlier ones that agree with it
            d.accepted = d.accepted or agrees(d, H, self.S, self.jc.pcm_chi2)
        with tm("backend.add"):
            self.graph.join(new, T, [d for d in pair.pool if d.accepted])
        pair.pool, pair.adj = [], {}
        self._stale = True
        self.merges[new] = self._merge_record(pair, new, clique)
        self._optimize()
        for other in self.pairs.values():                 # now both in: gate what waited
            if other.pool and other.r in self.graph.joined and other.s in self.graph.joined:
                for d in other.pool:
                    d.accepted = self._agrees(d)
                    if d.accepted:
                        with tm("backend.add"):
                            self.graph.cross(d)
                other.pool, other.adj = [], {}
        self._optimize()

    def _optimize(self) -> None:
        with self.timers("backend.optimize"):
            self.graph.optimize()
        if self._stale:
            self.timeline.append((self.now, len(self.accepted), {r: self.T(r) for r in self.names[1:]}))
            self._stale = False

    def _select(self, final: bool) -> None:
        """CoMMerge: each pair's regions closed so far (every one, ``final``), best mean first,
        until ``commerge.regions`` have been taken in all."""
        cc = self.cc
        if cc is None:
            return
        for pair in self.pairs.values():
            with self.timers("commerge.label"):
                aff = pair.scores(cc.normalize, cc.min_entries)
                regs = pair_regions(self, (pair.r, pair.s), aff, final)
            for reg in regs:
                if cc.regions and len(self.regions) >= cc.regions:
                    return
                if reg in pair.taken:
                    continue
                # z-scores move as the matrix grows, so a taken region comes back with a new mean or a
                # shifted box: under normalize z a box overlapping a taken one is the same place again
                if cc.normalize == "z" and any(reg.a0 < t.a1 and t.a0 < reg.a1 and reg.b0 < t.b1 and t.b0 < reg.b1
                                               for t in pair.taken):
                    continue
                pair.taken.add(reg)
                self._region(pair, reg)
