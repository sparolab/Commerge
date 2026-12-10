"""Commerge++ on InLiER++'s uplink (PROTOCOL v1): the server half of inlierpp-stage1's ``merge.Server``.

``pip install "commergepp[inlier]"`` (InLiER >= 1.2.1)::

    from commergepp.inlier import Server, load

    cfg = load("run.yaml", sensor="Aeva")       # commergepp, inlierpp.inlier, inlierpp.descriptor.r, uplink
    srv = Server("ab", cfg)
    # a robot's stream key must equal cfg.key; then, per keyframe payload as it comes in:
    srv.receive("a", payload)
    srv.step()
    srv.finish()
    srv.T("b")                                  # B's frame -> A's, None until B joins
"""
from commergepp.inlier.config import InlierServerConfig, load
from commergepp.inlier.protocol import Keyframe, keypoints, parse, stream_key
from commergepp.inlier.register import Tracks, mutual_ratio, refine, submap
from commergepp.inlier.server import Server, Side

__all__ = ["InlierServerConfig", "Keyframe", "Server", "Side", "Tracks", "keypoints", "load", "mutual_ratio",
           "parse", "refine", "stream_key", "submap"]
