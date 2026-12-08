"""Cross matches as hypotheses of one robot's frame in another's, and what the join does with them:
PCM's pairwise consistency (:func:`consistent`), the largest consistent set (:func:`max_clique`), how far
it spreads (:func:`span`), the robust fit of the transform (:func:`fit`) and the gate after (:func:`agrees`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Set

import gtsam
import numpy as np

__all__ = ["Cross", "agrees", "consistent", "fit", "max_clique", "span"]

inv = np.linalg.inv


@dataclass
class Cross:
    """One verified cross match between robot ``ra``'s keyframe ``a`` and robot ``rb``'s ``b`` (A's
    and B's by default).  ``T`` is ``ra`` <- ``rb``, ``p_a = T @ p_b``; ``score`` the host's
    match or registration score, 0 when verification failed.  ``X_a``, ``X_b`` are the
    two keyframes' poses in their own robot's frame."""

    a: int
    b: int
    score: float
    T: np.ndarray
    X_a: np.ndarray
    X_b: np.ndarray
    accepted: bool = False
    ra: str = "a"
    rb: str = "b"

    @property
    def H(self) -> np.ndarray:
        """The transform it implies, ``rb``'s frame -> ``ra``'s."""
        return self.X_a @ self.T @ inv(self.X_b)




def _chi2(e: np.ndarray, S: np.ndarray) -> float:
    return float(e @ np.linalg.solve(S, e))


def consistent(c: Cross, d: Cross, S: np.ndarray, chi2: float) -> bool:
    """PCM: B's way from ``c``'s B keyframe to ``d``'s, ``d``'s match over to A, A's way back to
    ``c``'s A keyframe and ``c``'s match back to B close the loop, up to both matches' noise ``S``
    (6x6, rotation first): chi^2 in ``c``'s B keyframe's frame.  The robots' own poses are taken as
    exact."""
    # ponytail: no odometry noise in the cycle -- right for gt poses; add a covariance that grows
    # with the distance travelled between the keyframes before trusting it on kiss poses
    M = inv(c.T) @ inv(c.X_a) @ d.X_a @ d.T             # d's B keyframe -> c's, through A
    e = gtsam.Pose3.Logmap(gtsam.Pose3(M @ inv(d.X_b) @ c.X_b))
    Ad = gtsam.Pose3(M).AdjointMap()
    return _chi2(e, S + Ad @ S @ Ad.T) <= chi2


def agrees(c: Cross, T_ab: np.ndarray, S: np.ndarray, chi2: float) -> bool:
    """``c``'s match against T_AB: its residual in its B keyframe's frame, chi^2 under ``S``."""
    return _chi2(gtsam.Pose3.Logmap(gtsam.Pose3(inv(c.T) @ inv(c.X_a) @ T_ab @ c.X_b)), S) <= chi2


def max_clique(adj: Dict[int, Set[int]]) -> Set[int]:
    """A largest clique of the graph ``adj`` (node -> neighbours): Bron-Kerbosch with pivoting."""
    # ponytail: exact and exponential in the worst case; fine on the few hypotheses before a merge
    best: Set[int] = set()

    def grow(r: Set[int], p: Set[int], x: Set[int]) -> None:
        nonlocal best
        if not p and not x:
            best = r if len(r) > len(best) else best
            return
        u = max(p | x, key=lambda w: len(adj[w] & p))
        for v in list(p - adj[u]):
            grow(r | {v}, p & adj[v], x & adj[v])
            p.remove(v)
            x.add(v)

    grow(set(), set(adj), set())
    return best


def span(crosses: Sequence[Cross]) -> float:
    """m: how far apart the B keyframes of ``crosses`` lie, at most."""
    P = np.array([c.X_b[:3, 3] for c in crosses])
    return float(np.linalg.norm(P[:, None] - P[None], axis=-1).max()) if len(P) else 0.0


def fit(crosses: Sequence[Cross], S: np.ndarray, T0: Optional[np.ndarray] = None) -> np.ndarray:
    """T_AB: the robust (Cauchy) fit to the hypotheses ``X_a Z X_b^-1`` of ``crosses``, each one's
    noise ``S`` in its B keyframe's frame -- a pose graph with T_AB its only node.  A match's
    rotation error, times the distance of its B keyframe from B's origin, moves its hypothesis a
    long way; weighting each in its own frame keeps that from mattering."""
    g = gtsam.NonlinearFactorGraph()
    for c in crosses:
        Ad = gtsam.Pose3(c.X_b).AdjointMap()             # S in the B keyframe's frame -> at T_AB
        # Cauchy at 3: a 6-dof inlier's whitened error is ~2.4, so 1 would down-weight the inliers too
        noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Cauchy.Create(3.0),
                                               gtsam.noiseModel.Gaussian.Covariance(Ad @ S @ Ad.T))
        g.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(c.H), noise))
    v = gtsam.Values()
    v.insert(0, gtsam.Pose3(crosses[0].H if T0 is None else T0))
    return gtsam.LevenbergMarquardtOptimizer(g, v).optimize().atPose3(0).matrix()
