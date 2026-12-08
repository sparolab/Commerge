"""Commerge++ on its own: two robots on one loop, B's frame turned and shifted from A's.  The
affinity is a Gaussian of the keyframes' true distance and ``register`` returns the true transform, so B must
join A and the anchor graph must hold B's true frame.  Needs gtsam; runs MEWC with HiGHS (SciPy) and, when
gurobipy is licensed, with Gurobi too, and checks both pick the same."""
import numpy as np
import pytest

gtsam = pytest.importorskip("gtsam")

from commergepp import CommergeppConfig, OnlineMerger, mewc  # noqa: E402


def _gurobi_ok():
    try:
        import gurobipy as gp
        with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as m:
            m.addVar()
            m.optimize()
        return True
    except Exception:
        return False


GUROBI = _gurobi_ok()
SOLVERS = ["highs"] + (["gurobi"] if GUROBI else [])
needs_gurobi = pytest.mark.skipif(not GUROBI, reason="gurobipy with a licence")


def pose(x, y, yaw):
    T = np.eye(4)
    T[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    T[:2, 3] = x, y
    return T


def loop(n, r=30.0):
    """``n`` keyframes round a circle of radius ``r`` (world frame), heading along it."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [pose(r * np.cos(t), r * np.sin(t), t + np.pi / 2) for t in th]


def run(solver):
    T_ab = pose(5.0, -3.0, 0.4)                         # B's frame -> A's (= the world)
    W = loop(90)
    X = {"a": W[:60], "b": [np.linalg.inv(T_ab) @ w for w in W[20:80]]}   # B starts a third of the way round
    world = {"a": W[:60], "b": W[20:80]}

    cfg = CommergeppConfig()
    cfg.commerge.normalize, cfg.commerge.threshold = "none", 0.3
    cfg.join.max_span = 20.0                            # a hypothesis per 20 m tile until B joins
    cfg.commerge.solver = solver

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
    return m, T_ab, cfg


@pytest.mark.parametrize("solver", SOLVERS)
def test_b_joins_at_its_true_frame(solver):
    m, T_ab, cfg = run(solver)
    assert "b" in m.merges, "B never joined"
    E = np.linalg.inv(T_ab) @ m.T("b")
    assert np.linalg.norm(E[:3, 3]) < 0.05
    assert np.degrees(np.linalg.norm(gtsam.Rot3(E[:3, :3]).xyz())) < 0.1
    assert len(m.accepted) >= cfg.join.min_clique


@needs_gurobi
def test_gurobi_equals_highs_online():
    """Same regions, same picked pairs, same hypotheses and the same join on the fixture."""
    g, _, _ = run("gurobi")
    h, _, _ = run("highs")
    key = lambda m: [(r["pair"], r["rows"], r["cols"], r["pairs"], [(c.a, c.b) for c in r["hyp"]]) for r in m.regions]
    assert key(g) == key(h)
    assert [(c.ra, c.a, c.rb, c.b) for c in g.accepted] == [(c.ra, c.a, c.rb, c.b) for c in h.accepted]
    assert np.allclose(g.T("b"), h.T("b"), atol=1e-9)


@needs_gurobi
@pytest.mark.parametrize("seed", range(20))
def test_gurobi_equals_highs_mewc(seed):
    """The same clique on random graphs (continuous weights: no ties)."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 40))
    M = np.triu(rng.random((n, n)) * (rng.random((n, n)) < rng.uniform(0.3, 0.9)), 1)
    assert sorted(mewc(M, solver="gurobi")) == sorted(mewc(M, solver="highs"))


def test_unknown_solver_is_a_clear_error():
    cfg = CommergeppConfig()
    cfg.commerge.solver = "cplex"
    with pytest.raises(ValueError, match="gurobi"):
        OnlineMerger("ab", cfg)


def test_missing_backend_names_the_other(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "gurobipy", None)      # as if gurobipy were not installed
    cfg = CommergeppConfig()                                 # default solver: gurobi
    with pytest.raises(ImportError, match="solver: highs"):
        OnlineMerger("ab", cfg)
