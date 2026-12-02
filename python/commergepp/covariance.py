"""The noise of a registration as a graph factor: the 6x6 covariance of a point-to-point fit from its
inlier pairs (:func:`hessian_cov`), which ``commerge.anchor_cov`` puts on a region's anchor factor, scaled
by ``commerge.anchor_cov_scale`` (and ``anchor_neff_voxel``); :func:`kabsch` for the cell-wise fits."""
from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = ["hessian_cov", "kabsch"]


def hessian_cov(P: np.ndarray, res: np.ndarray) -> np.ndarray:
    """anchor_cov / cellwise: the 6x6 covariance (gtsam Pose3 tangent, rotation first) of a point-to-point
    registration ``q = Z p`` at its optimum, perturbed on the right (``Z Exp(xi)``), from its pairs' points ``P``
    (in Z's right-hand frame) and residual norms ``res``: ``(sum J_i^T J_i / s^2)^-1``, ``J_i = R [-[p_i]x, I]``
    (``R`` drops out of ``J^T J``), ``s^2 = sum res^2 / (3n - 6)``."""
    H = np.zeros((6, 6))
    for p in P:
        S = np.array([[0, -p[2], p[1]], [p[2], 0, -p[0]], [-p[1], p[0], 0]])
        J = np.hstack([-S, np.eye(3)])
        H += J.T @ J
    s2 = float(np.sum(res ** 2) / max(1, 3 * len(P) - 6))
    return np.linalg.inv(H / max(s2, 1e-6))


def _kabsch(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``Q ~ T P`` by least squares (cell-wise fits), and each pair's residual."""
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    Rm = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rm, mq - Rm @ mp
    return T, np.linalg.norm(P @ Rm.T + T[:3, 3] - Q, axis=1)

kabsch = _kabsch
