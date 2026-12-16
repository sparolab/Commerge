"""The back end: one iSAM2 pose graph over every robot's keyframes (gtsam), anchor-based.

Nodes are keyframes, keyed ``a<k>`` / ``b<k>`` / ... by robot and scan index, each in its own
robot's frame, and one anchor per robot, keyed by its upper-case letter: the transform from that
robot's frame to the reference robot's (the first one, whose anchor is held at identity) -- the
multi-session anchors of LT-mapper (Kim & Ng's anchor nodes).  A keyframe in the reference frame
is its robot's anchor times it.

Each robot's first keyframe is held at its given pose in its own frame; its consecutive keyframes
are tied by their relative pose in the poses the run is given (``pipeline.poses``), its sigmas
growing with the distance between them -- odometry drifts per metre, and looser odometry lets
every cross match's error bend the robot's own trajectory -- and each of its own closures by its
verified relative pose: ``p_match = T @ p_query`` is ``inv(X_match) X_query = T``.  So a robot's
own graph is optimised from its first keyframe on, merged or not.

A robot's anchor enters once it joins (:meth:`MultiGraph.join`), at the merge's estimate of it.
A cross match between two joined robots' keyframes is :class:`AnchoredBetween`:
``inv(A_i X_i) A_j X_j = T``.  Each later region's matches (:meth:`MultiGraph.cross`) are one more
incremental update: T_AB_2 is optimised against T_AB_1 rather than replacing it.  Closures and
cross matches are Cauchy-robust, and a cross match scoring below ``ref`` (``verify.threshold``, 0
for none) is weaker by ``ref / score`` in sigma.
"""
from __future__ import annotations

from functools import partial
from typing import Dict, Iterable, List, Optional, Tuple

import gtsam
import numpy as np

from commergepp.config import BackendConfig

__all__ = ["CAUCHY", "LOOP_UPDATES", "AnchoredBetween", "MultiGraph"]

#: extra iSAM2 updates after a closure or cross match, so its correction spreads before the next
LOOP_UPDATES = 4
#: Cauchy scale on closures and cross matches: a 6-dof inlier's whitened error is ~2.4
CAUCHY = 3.0
#: rad / m: an anchor's own prior, too loose to matter once cross matches tie it down
ANCHOR_SIGMA = 1e3

Key = Tuple[str, int]


def _sigmas(rot: float, trans: float) -> gtsam.noiseModel.Diagonal:
    return gtsam.noiseModel.Diagonal.Sigmas(np.array([rot] * 3 + [trans] * 3))  # Pose3: rot, trans


def _robust(rot: float, trans: float) -> gtsam.noiseModel.Robust:
    return gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Cauchy.Create(CAUCHY),
                                          _sigmas(rot, trans))


def _sym(k: Key) -> int:
    return gtsam.symbol(k[0], k[1])


def _anchor(r: str) -> int:
    return gtsam.symbol(r.upper(), 0)


def _anchored_error(measured: gtsam.Pose3, this: gtsam.CustomFactor, v: gtsam.Values,
                    H: Optional[List[np.ndarray]]) -> np.ndarray:
    """``Local(measured, inv(A_i X_i) A_j X_j)`` over keys ``(X_i, X_j, A_i, A_j)``, as LT-mapper's
    ``BetweenFactorWithAnchoring``."""
    xi, xj, ai, aj = (v.atPose3(k) for k in this.keys())
    J = [np.zeros((6, 6), order="F") for _ in range(8)]
    hi = ai.compose(xi, J[0], J[1])                  # d/dA_i, d/dX_i
    hj = aj.compose(xj, J[2], J[3])
    hx = hi.between(hj, J[4], J[5])                  # d/dh_i, d/dh_j
    d = measured.between(hx, np.zeros((6, 6), order="F"), J[6])
    e = gtsam.Pose3.Logmap(d, J[7])
    if H is not None:
        L = J[7] @ J[6]
        H[0] = L @ J[4] @ J[1]
        H[1] = L @ J[5] @ J[3]
        H[2] = L @ J[4] @ J[0]
        H[3] = L @ J[5] @ J[2]
    return e


def AnchoredBetween(ki: int, kj: int, ai: int, aj: int, T: np.ndarray, noise) -> gtsam.CustomFactor:
    """A cross match ``T`` (``p_i = T p_j``) between keyframes ``ki`` and ``kj`` of two robots,
    through their anchors ``ai`` and ``aj``."""
    return gtsam.CustomFactor(noise, [ki, kj, ai, aj], partial(_anchored_error, gtsam.Pose3(T)))


class MultiGraph:
    """Keyframes, closures and cross matches in; optimised poses out (:attr:`estimate`, in the
    reference robot's frame for every joined robot, in its own for the rest)."""

    def __init__(self, cfg: Optional[BackendConfig] = None, ref: float = 0.0, reference: str = "a") -> None:
        cfg = cfg if cfg is not None else BackendConfig()
        p = gtsam.ISAM2Params()
        p.setFactorization(cfg.factorization.upper())   # QR: Cholesky squares the condition number, long lossy chains go indeterminate
        self.isam = gtsam.ISAM2(p)
        self._odom = (cfg.odom_rot, cfg.odom_trans)            # per m travelled
        self._loop = _robust(cfg.loop_rot, cfg.loop_trans)
        self._cross_sigmas, self._ref = (cfg.cross_rot, cfg.cross_trans), ref
        self._prior = _sigmas(1e-6, 1e-6)
        self.given: Dict[Key, np.ndarray] = {}                # keyframe -> its given pose, own frame
        self._last: Dict[str, int] = {}                       # robot -> its newest keyframe
        self.reference = reference
        self.joined = {reference}
        self.first: Dict[str, int] = {}                       # robot -> its first keyframe
        self._g, self._v = gtsam.NonlinearFactorGraph(), gtsam.Values()   # not yet in iSAM2
        self._loops = 0                                       # closures / cross matches in _g
        self._g.add(gtsam.PriorFactorPose3(_anchor(reference), gtsam.Pose3(), self._prior))
        self._v.insert(_anchor(reference), gtsam.Pose3())
        self._own: Dict[Key, np.ndarray] = {}                 # optimised, own frame
        self.anchors: Dict[str, np.ndarray] = {reference: np.eye(4)}
        self.estimate: Dict[Key, np.ndarray] = {}

    def add(self, r: str, k: int, T_ws: np.ndarray, loops: Iterable[Tuple[int, np.ndarray]] = ()) -> int:
        """Robot ``r``'s keyframe ``k`` at its given pose (its own frame), with its closures
        ``(match, T)`` to its earlier keyframes -- but those to one the graph never got (its message
        lost, ``uplink.drop``): how many it skipped.  Its odometry factor is to the robot's last
        keyframe in, wherever the ones between went.  Call :meth:`optimize` after."""
        self.given[(r, k)] = T_j = np.array(T_ws, dtype=np.float64)
        j = _sym((r, k))
        i = self._last.get(r)
        if i is None:
            self.first[r] = k
            self._g.add(gtsam.PriorFactorPose3(j, gtsam.Pose3(T_j), self._prior))
            X = T_j
        else:
            d = np.linalg.inv(self.given[(r, i)]) @ T_j
            m = max(1.0, float(np.linalg.norm(d[:3, 3])))
            self._g.add(gtsam.BetweenFactorPose3(_sym((r, i)), j, gtsam.Pose3(d),
                                                 _sigmas(m * self._odom[0], m * self._odom[1])))
            X = self._own_pose((r, i)) @ d                     # from i's optimised pose
        self._v.insert(j, gtsam.Pose3(X))
        skipped = 0
        for m, T in loops:
            if (r, m) not in self.given:
                skipped += 1
                continue
            self._g.add(gtsam.BetweenFactorPose3(_sym((r, m)), j, gtsam.Pose3(T), self._loop))
            self._loops += 1
        self._last[r] = k
        return skipped

    def join(self, r: str, T: np.ndarray, crosses: Iterable = ()) -> None:
        """Robot ``r`` into the reference frame: its anchor in at ``T`` (its frame -> the
        reference's), tied by ``crosses``.  Call :meth:`optimize` after."""
        self.joined.add(r)
        self._g.add(gtsam.PriorFactorPose3(_anchor(r), gtsam.Pose3(T), _sigmas(ANCHOR_SIGMA, ANCHOR_SIGMA)))
        self._v.insert(_anchor(r), gtsam.Pose3(T))
        self.anchors[r] = np.array(T, dtype=np.float64)
        for c in crosses:
            self.cross(c)

    def cross(self, c) -> None:
        """An accepted cross match (:class:`commergepp.hypothesis.Cross`, robots ``c.ra`` and ``c.rb``,
        both joined), its sigmas scaled up by ``ref / score`` if it scored below ``ref``."""
        k = max(1.0, self._ref / max(c.score, 1e-3))
        split = getattr(c, "split", None)                # clique split: c's cells in its place
        if split:
            k *= c.split_scale
        for d in split or [c]:
            cov = getattr(d, "cov", None)                # a registration-Hessian covariance, if it has one
            noise = (_robust(*(k * x for x in self._cross_sigmas)) if cov is None else
                     gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Cauchy.Create(CAUCHY),
                                                    gtsam.noiseModel.Gaussian.Covariance(k * k * cov)))
            self._g.add(AnchoredBetween(_sym((d.ra, d.a)), _sym((d.rb, d.b)), _anchor(d.ra), _anchor(d.rb), d.T, noise))
        self.factors = getattr(self, "factors", 0) + len(split or [c])
        self._loops += 1

    def optimize(self) -> None:
        """One iSAM2 update with whatever came in since the last, more if it held a loop."""
        if self._g.size() == 0 and self._v.size() == 0:
            return
        self.isam.update(self._g, self._v)
        for _ in range(LOOP_UPDATES if self._loops else 0):
            self.isam.update()
        self._g, self._v, self._loops = gtsam.NonlinearFactorGraph(), gtsam.Values(), 0
        est = self.isam.calculateEstimate()
        self.anchors = {r: est.atPose3(_anchor(r)).matrix() for r in self.joined}
        self._own = {k: est.atPose3(_sym(k)).matrix() for k in self.given if est.exists(_sym(k))}
        self.estimate = {k: self.anchors.get(k[0], np.eye(4)) @ X for k, X in self._own.items()}

    def T(self, r: str) -> Optional[np.ndarray]:
        """Robot ``r``'s frame -> the reference's: its anchor, ``None`` until it joins."""
        return self.anchors.get(r) if r in self.joined else None

    def _own_pose(self, k: Key) -> np.ndarray:
        if k in self._own:
            return self._own[k]
        return self._v.atPose3(_sym(k)).matrix()

    def pose(self, k: Key) -> np.ndarray:
        """``k``'s latest pose, in the reference frame if its robot joined (else its own)."""
        A = self.anchors.get(k[0], np.eye(4)) if k[0] in self.joined else np.eye(4)
        return A @ self._own_pose(k)
