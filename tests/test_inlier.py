"""commergepp.inlier against InLiER++'s uplink v1 fixture (``tests/fixtures/uplink_v1.npz``, copied from InLiER++'s
``fixtures/``: HeLiPR Town1 Aeva, scans 14800-15260, 72 keyframes, InLiER's default config, incremental, 4 bits).
The decode must give what the spec's reader gives (``dec_*``); then the stream fed as two robots that drove the same
path must join B to A at the identity."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("inlier")
gtsam = pytest.importorskip("gtsam")

from commergepp.inlier import Server, Tracks, keypoints, load, parse  # noqa: E402

FIX = np.load(Path(__file__).parent / "fixtures" / "uplink_v1.npz")
N = len(FIX["in_k"])


def row(name, i):
    off = FIX[name + "_off"]
    return FIX[name][off[i]:off[i + 1]]


def payload(i):
    return row("inc", i).tobytes()


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    p = tmp_path_factory.mktemp("cfg") / "run.yaml"
    p.write_text("uplink: {incremental: true, residual_bits: 4}\n"
                 "commergepp: {join: {max_span: 40.0},\n"   # 191 m of path: tiles give one hypothesis each
                 "             commerge: {solver: highs, affinity: ratio, fit_score: mutual}}\n")
    return load(p)


def test_key(cfg):
    assert cfg.key == int(FIX["key"])


def test_decode(cfg):
    ic, tracks = cfg.inlier.inlier, Tracks()
    for i in range(N):
        m = parse(payload(i), cfg.residual_bits, cfg.incremental)
        assert m.k == FIX["in_k"][i]
        np.testing.assert_array_equal(m.T_ws, FIX["dec_pose"][i])
        np.testing.assert_allclose(m.T_ground, FIX["dec_T_ground"][i], atol=1e-12)
        assert m.base == FIX["dec_base"][i]
        np.testing.assert_array_equal(m.token_id.astype(np.int64), row("dec_tok", i))
        p = keypoints(m.token_id, m.T_ground, ic, m.codes, m.bits).p if m.n else np.zeros((0, 3))
        np.testing.assert_allclose(p, row("dec_p", i), atol=1e-9)
        tracks.apply(m, ic)
        np.testing.assert_array_equal(tracks.members, row("dec_members", i))
        assert [j for j, _ in m.loops] == row("dec_loop_match", i).tolist()
        np.testing.assert_array_equal(np.array([T.ravel() for _, T in m.loops]).reshape(-1, 16), row("dec_loop_T", i))
        assert m.nbytes + m.loop_bytes == len(payload(i)) - 2 * ((not m.n) + (not len(m.flips)))


def test_parse_rejects_truncated(cfg):
    with pytest.raises(ValueError):
        parse(payload(0)[:20], cfg.residual_bits, cfg.incremental)


def test_same_path_joins_at_identity(cfg):
    srv = Server("ab", cfg)
    for i in range(N):
        for r in "ab":
            srv.receive(r, payload(i))
        srv.step()
    srv.finish()
    T = srv.T("b")
    assert T is not None, f"B never joined: {len(srv.regions)} regions, {len(srv.hyp)} hypotheses"
    assert np.linalg.norm(T[:3, 3]) < 0.5
    assert np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))) < 1.0
    assert srv.uplink("a") == srv.uplink("b") > 0
