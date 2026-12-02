"""Commerge++ on its own: two robots on one loop, B's frame turned and shifted from A's.  The
affinity is a Gaussian of the keyframes' true distance and ``register`` returns the true transform, so B must
join A and the anchor graph must hold B's true frame.  Needs gtsam and Gurobi (MEWC)."""
import numpy as np
import pytest

gtsam = pytest.importorskip("gtsam")
pytest.importorskip("gurobipy")

from commergepp import CommergeppConfig, OnlineMerger  # noqa: E402


def pose(x, y, yaw):
    T = np.eye(4)
    T[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    T[:2, 3] = x, y
    return T


def loop(n, r=30.0):
    """``n`` keyframes round a circle of radius ``r`` (world frame), heading along it."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [pose(r * np.cos(t), r * np.sin(t), t + np.pi / 2) for t in th]


def test_b_joins_at_its_true_frame():
    T_ab = pose(5.0, -3.0, 0.4)                         # B's frame -> A's (= the world)
    W = loop(90)
    X = {"a": W[:60], "b": [np.linalg.inv(T_ab) @ w for w in W[20:80]]}   # B starts a third of the way round
    world = {"a": W[:60], "b": W[20:80]}

    cfg = CommergeppConfig()
    cfg.commerge.normalize, cfg.commerge.threshold = "none", 0.3
    cfg.join.max_span = 20.0                            # a hypothesis per 20 m tile until B joins

    def register(ra, SA, rb, SB, a0, b0):
        """The true ``p_a = T p_b`` between keyframe a0 of ``ra`` and b0 of ``rb``: a perfect registration."""
        Xa, Xb = X[ra][a0], X[rb][b0]
        return np.linalg.inv(Xa) @ T_ab @ Xb, 0.9, None

    m = OnlineMerger("ab", cfg, register=register)
    seen = {"a": [], "b": []}
    for k in range(60):
        for r, o in (("a", "b"), ("b", "a")):
            m.keyframe(r, k, X[r][k])
            d = np.array([np.linalg.norm(world[r][k][:3, 3] - world[o][j][:3, 3]) for j in seen[o]])
            m.observe(r, k, X[r][k], {o: np.exp(-d ** 2 / 8.0)})
            seen[r].append(k)
        m.step()
    m.finish()

    assert "b" in m.merges, "B never joined"
    E = np.linalg.inv(T_ab) @ m.T("b")
    assert np.linalg.norm(E[:3, 3]) < 0.05
    assert np.degrees(np.linalg.norm(gtsam.Rot3(E[:3, :3]).xyz())) < 0.1
    assert len(m.accepted) >= cfg.join.min_clique
