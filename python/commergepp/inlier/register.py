"""What the server does with InLiER keyframes past decoding (from inlierpp-stage1 ``merge.py`` /
``register.py``, b2fb9e4):

* :class:`Tracks` -- ``uplink.incremental``: a robot's track table, its keyframes rebuilt from it;
* :func:`submap` -- one robot's keyframes stacked into one scan at an anchor;
* :func:`refine` -- registration past InLiER's verify (a copy of InLiER++'s ``inlierpp.register.refine``);
* :func:`mutual_ratio` -- two keyframes' match score, the same whichever is the query."""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np
from inlier import InLiER_Config, InLiER_Keypoints, InLiER_Tokens, tokenize_with_classes, unpack_token_ids
from scipy.spatial import cKDTree

from commergepp.inlier.protocol import Keyframe, keypoints

__all__ = ["FIT", "ICP_GATES", "RATIO_RADIUS", "REACH_SLACK", "Tracks", "mutual_ratio", "refine", "submap"]

#: m: :func:`refine`'s search for the translation InLiER misses, either way in x and y, and its step
GRID, GRID_STEP = 12.0, 1.0
#: m: ICP's correspondence gates, coarse to fine, and its iterations at each
ICP_GATES, ICP_ITERS = (3.0, 2.0, 1.0, 0.5), 15
#: m: a keypoint fits within this of the other side's, for :func:`refine`'s score
FIT = 0.5
#: keypoints of ``P`` the x-y search scores each shift by, at most (evenly spaced)
GRID_POINTS = 256
#: ``commerge.ratio: mutual``: keypoints pair within this many times verify's radius
RATIO_RADIUS = 1.0
#: m: how far a track may move after it was sent, in the server's ``reach`` (:class:`Tracks`)
REACH_SLACK = 2.0


def _shape_bins(token_id: np.ndarray, cfg: InLiER_Config) -> np.ndarray:
    return unpack_token_ids(token_id, int(cfg.N_r), int(max(1, cfg.N_s)), int(max(1, cfg.N_a)))[2]


class Tracks:
    """The server's side of ``uplink.incremental`` for one robot: each track where it was first sent (the
    robot's world) and its shape class then, and the last keyframe's members.  A keyframe is rebuilt from
    them, tokenised afresh in its own frame as :func:`submap` does.  A track it never got -- its message
    lost -- is a hole (NaN, shape class -1), left out of every keyframe; that message's flips are missed
    too, so its tracks that left stay listed, and those that came back stay out, until a later flip turns
    them.  A track leaves a keyframe mostly by falling more than ``descriptor.r`` behind it, so the
    rebuild leaves out every listed track farther than that (``reach``)."""

    def __init__(self) -> None:
        self.p = np.zeros((0, 3))                       # the robot's world, by link index; NaN: a hole
        self.cls = np.zeros(0, dtype=np.int16)          # -1: a hole
        self.members = np.zeros(0, dtype=np.int64)      # link indices, sorted (holes too)

    def apply(self, msg: Keyframe, cfg: InLiER_Config, reach: float = math.inf
              ) -> Tuple[InLiER_Keypoints, InLiER_Tokens]:
        """Keyframe ``msg``: its new tracks into the table at ``msg.base`` on (holes before them where the
        table falls short), its members changed by its flips, and its keypoints and tokens, in ``members``
        order less the holes and those farther than ``reach`` (m, xy) from it."""
        T = np.asarray(msg.T_ws, dtype=np.float64)
        hi = msg.base + msg.n
        if msg.n:
            kp = keypoints(msg.token_id, msg.T_ground, cfg, msg.codes, msg.bits)
            if hi > len(self.p):
                self.p = np.vstack([self.p, np.full((hi - len(self.p), 3), np.nan)])
                self.cls = np.r_[self.cls, np.full(hi - len(self.cls), -1, dtype=np.int16)]
            self.p[msg.base:hi] = np.asarray(kp.p) @ T[:3, :3].T + T[:3, 3]
            self.cls[msg.base:hi] = _shape_bins(msg.token_id, cfg)
        self.members = np.union1d(np.setxor1d(self.members, msg.flips), np.arange(msg.base, hi))
        idx = self.members[self.members < len(self.p)]
        idx = idx[~np.isnan(self.p[idx, 0])]
        idx = idx[np.hypot(*(self.p[idx, :2] - T[:2, 3]).T) <= reach]
        kp = InLiER_Keypoints(p=(self.p[idx] - T[:3, 3]) @ T[:3, :3],
                              T_ground=np.asarray(msg.T_ground, dtype=np.float64))
        return kp, tokenize_with_classes(kp, self.cls[idx], cfg)


def submap(frames: Sequence[Tuple[np.ndarray, InLiER_Keypoints, InLiER_Tokens]], anchor: int,
           cfg: InLiER_Config, radius: float = 0.5, sources: bool = False):
    """One robot's keyframes ``(pose, keypoints, tokens)`` as one scan in ``frames[anchor]``'s sensor frame:
    keypoints moved there by the robot's own poses, none within ``radius`` of one kept before it, and
    tokenised afresh there, each keypoint's shape class kept from its own token.  ``sources``: also each
    kept keypoint's frame (index into ``frames``)."""
    X0, kp0, _ = frames[anchor]
    P, sb = [], []
    for X, kp, tok in frames:
        T = np.linalg.inv(X0) @ X
        P.append(np.asarray(kp.p) @ T[:3, :3].T + T[:3, 3])
        sb.append(_shape_bins(tok.token_id, cfg))
    P, sb = np.vstack(P), np.concatenate(sb)
    keep = np.ones(len(P), dtype=bool)
    for i, near in enumerate(cKDTree(P).query_ball_point(P, radius)):
        if keep[i]:
            keep[[j for j in near if j > i]] = False
    kp = InLiER_Keypoints(p=P[keep], T_ground=kp0.T_ground)
    tok = tokenize_with_classes(kp, sb[keep], cfg)
    if sources:
        src = np.concatenate([np.full(len(np.asarray(f[1].p)), i) for i, f in enumerate(frames)])[keep]
        return kp, tok, src
    return kp, tok


def refine(P: np.ndarray, Q: np.ndarray, T: np.ndarray, fit: float = FIT, gates: Sequence[float] = ICP_GATES,
           near: float = 1.0) -> Tuple[np.ndarray, float]:
    """``Q ~ T P`` refined from ``T`` (InLiER's: its rotation is good, its translation pulled to nought):
    the x-y shift within ``GRID`` putting the most of ``P`` within ``near`` of ``Q``, then point-to-point
    ICP over ``gates``.  Returns it and its fit, the share of ``P`` within ``fit`` of ``Q``."""
    if len(P) < 10 or len(Q) < 10:
        return T, 0.0
    tree = cKDTree(Q)
    Pt = P[::max(1, len(P) // GRID_POINTS)] @ T[:3, :3].T + T[:3, 3]
    steps = np.arange(-GRID, GRID + 1e-9, GRID_STEP)
    best, shift = -1.0, (0.0, 0.0)
    for dx in steps:
        for dy in steps:
            d, _ = tree.query(Pt + (dx, dy, 0.0), distance_upper_bound=near)
            f = float(np.mean(np.isfinite(d)))
            if f > best:
                best, shift = f, (dx, dy)
    T = T.copy()
    T[:2, 3] += shift
    for gate in gates:
        for _ in range(ICP_ITERS):
            Pt = P @ T[:3, :3].T + T[:3, 3]
            d, j = tree.query(Pt, distance_upper_bound=gate)
            ok = np.isfinite(d)
            if ok.sum() < 10:
                return T, 0.0
            a, b = Pt[ok], Q[j[ok]]
            ma, mb = a.mean(0), b.mean(0)
            U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
            R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            dT = np.eye(4)
            dT[:3, :3], dT[:3, 3] = R, mb - R @ ma
            T = dT @ T
    d, _ = tree.query(P @ T[:3, :3].T + T[:3, 3], distance_upper_bound=fit)
    return T, float(np.mean(np.isfinite(d)))


def mutual_ratio(p_q: np.ndarray, p_d: np.ndarray, T: np.ndarray, dist: float,
                 tree_q: Optional[cKDTree] = None, tree_d: Optional[cKDTree] = None) -> float:
    """Two keyframes' keypoints, ``p_d ~ T p_q``: the share of the sparser keyframe's keypoints paired
    one-to-one (mutual nearest neighbours) with the other's within ``dist``.  The same whichever is the
    query, and at most 1.  ``tree_q`` / ``tree_d``: KD-trees of ``p_q`` / ``p_d`` in their own frames, if
    the caller keeps them."""
    if not len(p_q) or not len(p_d):
        return 0.0
    tree_q = cKDTree(p_q) if tree_q is None else tree_q
    tree_d = cKDTree(p_d) if tree_d is None else tree_d
    R, t = T[:3, :3], T[:3, 3]
    ub = np.nextafter(dist, np.inf)                     # the queries' bound is strict; a pair may sit at dist
    dq, iq = tree_d.query(p_q @ R.T + t, distance_upper_bound=ub)
    ok = np.flatnonzero(dq <= dist)
    if not len(ok):
        return 0.0
    _, back = tree_q.query((p_d[iq[ok]] - t) @ R, distance_upper_bound=ub)
    return int(np.sum(back == ok)) / min(len(p_q), len(p_d))
