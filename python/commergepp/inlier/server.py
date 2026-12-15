"""Commerge++ on InLiER++'s uplink: :class:`Server`, an :class:`commergepp.OnlineMerger` that reads the
robots' PROTOCOL v1 payloads, scores the affinity with InLiER (BEAM, verify, :func:`mutual_ratio`) and
registers a region's submaps with InLiER plus :func:`refine`.  The server half of inlierpp-stage1's
``merge.Server`` (b2fb9e4); the rest of it is ``OnlineMerger``.  ``commergepp.select: commerge`` only;
``affinity: mint`` (the robots asked for tokens) and asking for keypoints are not online."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

import numpy as np
from inlier import InLiER_Keypoints, InLiER_Matcher, InLiER_Tokens
from scipy.spatial import cKDTree

from commergepp.hypothesis import Cross
from commergepp.merger import OnlineMerger, Pair, Robot
from commergepp.inlier.config import InlierServerConfig
from commergepp.inlier.protocol import keypoints, parse
from commergepp.inlier.register import FIT, RATIO_RADIUS, REACH_SLACK, Tracks, mutual_ratio, refine, submap

#: threads scoring one keyframe's ``affinity: ratio`` candidates at once (InLiER's verify and SciPy's KD-tree
#: queries release the GIL; each verify keeps its own OpenMP threads, so a score does not change); 1: one after
#: another.  Read when a :class:`Server` is made; the host sets it (as :data:`commergepp.selection.threads`)
workers = 1

__all__ = ["Server", "Side"]

inv = np.linalg.inv


class Side(Robot):
    """What the server holds of one robot: :class:`commergepp.Robot`'s poses and order, its keyframes'
    keypoints and tokens as rebuilt, a database of its tokens, and what it sent."""

    def __init__(self, ic) -> None:
        super().__init__()
        self.db = InLiER_Matcher(ic.inlier, ic.shortlist, ic.beam)   # its tokens
        self.kf: Dict[int, Tuple[InLiER_Keypoints, InLiER_Tokens]] = {}
        self.trees: Dict[int, Tuple[InLiER_Keypoints, cKDTree]] = {}  # mutual_ratio's: keyframe -> (keypoints, tree)
        self.tracks = Tracks()                          # uplink.incremental
        self.loop_bytes = 0                             # its closures, sent for the graph
        self.closures = 0
        self.orphans = 0                                # its closures to a keyframe the server never got: skipped


class Server(OnlineMerger):
    """Robots ``names`` (the first one's frame is the map) on ``cfg`` (:func:`commergepp.inlier.load`).
    Per payload :meth:`receive`, then :meth:`step` per batch and :meth:`finish` at the end."""

    def __init__(self, names: Sequence[str], cfg: InlierServerConfig) -> None:
        ic, cp = cfg.inlier, cfg.commergepp
        if cp.select != "commerge" or cp.commerge.affinity == "mint":
            raise ValueError("commergepp.inlier: select commerge with affinity beam, beam_shortlist or ratio")
        names = "".join(names)
        super().__init__(names, cp, sides={r: Side(ic) for r in names})
        self.ic = ic
        self.key = cfg.key
        self.bits, self.incremental = cfg.residual_bits, cfg.incremental
        self._verify = replace(ic.verify, inlier_dist_thresh=self.vc.inlier_dist)
        # uplink.incremental: how far from a keyframe a track of it can lie on the server -- descriptor.r plus
        # REACH_SLACK for the track moving since it was sent, plus half a residual step in range and azimuth
        b = ic.inlier
        self.reach = (cfg.r + REACH_SLACK
                      + math.hypot(float(min(b.r_max, b.xy_max)) / int(b.N_r),
                                   cfg.r * 2 * math.pi / int(max(1, b.N_a))) / 2 ** (self.bits + 1))
        # incremental at 0 bits: only bin centres -- every keypoint radius of a region's registration is
        # verify.inlier_dist (InLiER's verify, refine's grid, ICP's gates 2x -> 1x, the fit)
        self.centres = self.incremental and not self.bits
        self._verify_points = self._verify if self.centres else ic.verify
        r = self.vc.inlier_dist
        self._refine = dict(fit=r, gates=(2 * r, 4 * r / 3, r), near=r) if self.centres else {}
        if self.vc.fit_dist is not None:                # the fit's radius (commerge.fit's share) on its own
            self._refine["fit"] = self.vc.fit_dist
        # affinity ratio's verify: one InLiER cell on residual-coded keypoints, verify.inlier_dist on bin centres
        self._verify_ratio = (replace(ic.verify, inlier_dist_thresh=float(ic.inlier.cell_size)) if self.bits
                              else self._verify)
        # (robot, keyframe, tokens, uncoded B, coded B, residuals B), as stage1's: coded is stage1's count
        self.sent: List[Tuple[str, int, int, int, int, int]] = []
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="ratio") if workers > 1 else None

    # ---------------------------------------------------------------- feeding it

    def receive(self, r: str, payload: bytes) -> int:
        """Robot ``r``'s next keyframe payload: into the pose graph with its closures, then one more row or
        column of each of its pairs' affinities.  Its keyframe id."""
        msg = parse(payload, self.bits, self.incremental)
        side = self.side[r]
        side.loop_bytes += msg.loop_bytes
        side.closures += len(msg.loops)
        side.orphans += self.keyframe(r, msg.k, msg.T_ws, msg.loops)
        with self.timers("server"):
            tok, kp = self._store(r, msg)
            scores = {o: self._affinity(self.side[o], tok, kp, (side, msg.k)) for o in self.names if o != r}
            self.observe(r, msg.k, msg.T_ws, scores)
        return msg.k

    def uplink(self, r: str) -> int:
        """Bytes robot ``r`` sent, as stage1 counted them: keyframe messages and closures."""
        return sum(m[4] for m in self.sent if m[0] == r) + self.side[r].loop_bytes

    # ---------------------------------------------------------------- hooks

    def _merge_record(self, pair: Pair, new: str, clique: List[Cross]) -> dict:
        g = super()._merge_record(pair, new, clique)
        g.update(messages=len(self.sent), uplink={r: self.uplink(r) for r in self.names})
        return g

    def _register(self, pair: Pair, SA: List[int], SB: List[int], a0: int, b0: int) -> Tuple[Cross, Tuple[int, int]]:
        """``pair.r``'s keyframes ``SA`` and ``pair.s``'s ``SB`` stacked into one submap each (:func:`submap`) at
        ``a0`` / ``b0``, and registered: InLiER (BEAM, verify) for the rotation, then :func:`refine` for the
        rest.  A :class:`Cross` scored by the refinement's fit (``commerge.fit_score``: refine's own, or
        ``mutual``, :func:`mutual_ratio` at that radius), and the two submaps' sizes."""
        R, C, ic, tm = self.side[pair.r], self.side[pair.s], self.ic, self.timers
        SA, SB = sorted(set(SA)), sorted(set(SB))
        cw = self.cc.cellwise or self.cc.anchor_cov
        with tm("verify.submap"):
            A = submap([(R.X[a], *R.kf[a]) for a in SA], SA.index(a0), ic.inlier, sources=cw)
            B = submap([(C.X[b], *C.kf[b]) for b in SB], SB.index(b0), ic.inlier, sources=cw)
        kp_a, tok_a, kp_b, tok_b = A[0], A[1], B[0], B[1]
        with tm("verify.inlier"):
            db = InLiER_Matcher(ic.inlier, ic.shortlist, ic.beam)
            db.add(0, tok_a)
            db.finalize(verbose=False)
            beam = db.beam_score(tok_b, [0], verbose=False)
        f, T = 0.0, np.eye(4)
        if beam.ids:
            shift = beam.best_shifts[0]
            with tm("verify.inlier"):
                v = db.verify(tok_b, kp_b, tok_a, kp_a, azimuth_shift=shift, config=self._verify, verbose=False)
            if v.success:                               # at verify.inlier_dist; posed at InLiER's own if it can
                with tm("verify.inlier"):
                    v2 = v if self._verify_points == self._verify else db.verify(
                        tok_b, kp_b, tok_a, kp_a, azimuth_shift=shift, config=self._verify_points, verbose=False)
                with tm("verify.refine"):
                    T, f = refine(np.asarray(kp_b.p), np.asarray(kp_a.p), (v2 if v2.success else v).T_sensor,
                                  **self._refine)
                    if f > 0.0 and self.cc.fit_score == "mutual":   # refine's share is of B's submap
                        f = mutual_ratio(np.asarray(kp_b.p), np.asarray(kp_a.p), T, self._refine.get("fit", FIT))
        c = Cross(a0, b0, f, T, R.X[a0], C.X[b0], ra=pair.r, rb=pair.s)
        if cw:                                          # the registration's inlier pairs, by source keyframe
            Pb, Qa = np.asarray(kp_b.p), np.asarray(kp_a.p)
            d, j = cKDTree(Qa).query(Pb @ T[:3, :3].T + T[:3, 3], distance_upper_bound=self._refine.get("fit", FIT))
            ok = np.isfinite(d)
            c.corr = dict(pb=Pb[ok], qa=Qa[j[ok]], kb=np.asarray(SB)[B[2][ok]], ka=np.asarray(SA)[A[2][j[ok]]],
                          rms=float(np.sqrt(np.mean(d[ok] ** 2))) if ok.any() else float("nan"))
        return c, (len(kp_a.p), len(kp_b.p))

    # ------------------------------------------------------------------

    def _store(self, r: str, msg) -> Tuple[InLiER_Tokens, InLiER_Keypoints]:
        """Robot ``r``'s keyframe decoded into its database, with its keypoints: from the residuals if it
        sent any, else the bins' centres; ``uplink.incremental``: rebuilt from its track table."""
        with self.timers("uplink.decode"):
            side = self.side[r]
            self.sent.append((r, msg.k, msg.n, msg.raw_nbytes, msg.nbytes, msg.res_bytes))
            if msg.base is not None:
                kp, tok = side.tracks.apply(msg, self.ic.inlier, self.reach)
            else:
                tok = InLiER_Tokens(token_id=msg.token_id)
                kp = keypoints(msg.token_id, msg.T_ground, self.ic.inlier, msg.codes, msg.bits)
            side.X[msg.k] = np.asarray(msg.T_ws, dtype=np.float64)
            side.db.add(msg.k, tok)
            side.kf[msg.k] = (kp, tok)
            return tok, kp

    def _affinity(self, side: Side, tok: InLiER_Tokens, kp: InLiER_Keypoints, q: Tuple[Side, int]) -> np.ndarray:
        """A keyframe's tokens (``q``: its robot's Side and key) against ``side``'s keyframes so far, in their
        order: ``commerge.affinity: beam``, BEAM against every one; ``beam_shortlist``, the MINT shortlist
        (``shortlist_topk``, or ``shortlist_pct``), then BEAM's best ``beam_topk`` of it at their BEAM score;
        ``ratio``, those verified, at their :meth:`_ratio`.  0 where the stage kept none."""
        tm = self.timers
        if self.cc.affinity == "beam":
            with tm("select.beam"):
                return self._beam(side.db, tok, side.keys)
        out = np.zeros(len(side.keys))
        if not side.keys or not len(tok):
            return out
        k = self.cc.shortlist_topk                        # InLiER clips it to the keyframes there are
        with tm("select.mint"):
            sl = side.db.shortlist(tok, topk=k, topk_pct=None if k else self.cc.shortlist_pct, verbose=False)
        if not sl.ids:
            return out
        with tm("select.beam"):
            beam = side.db.beam_score(tok, sl.ids, topk=self.cc.beam_topk, verbose=False)
        ids, scores = beam.ids, beam.scores
        if self.cc.affinity == "ratio":
            def one(js):
                return self._ratio(tok, kp, q, (side, js[0]), js[1], self._verify_ratio)
            jobs = list(zip(ids, beam.best_shifts))
            scores = list(self._pool.map(one, jobs)) if self._pool else [one(js) for js in jobs]
        at = {k: i for i, k in enumerate(side.keys)}
        for k, sc in zip(ids, scores):
            out[at[k]] = sc
        return out

    def _ratio(self, q_tok, q_kp, q: Tuple[Side, int], d: Tuple[Side, int], shift, cfg) -> float:
        """One verified cell of ``affinity: ratio``: ``commerge.ratio: mutual``, :func:`mutual_ratio` at
        verify's pose within :data:`RATIO_RADIUS` times verify's radius; ``query``, InLiER's keypoint inlier
        ratio; 0 if verify fails."""
        d_kp, d_tok = d[0].kf[d[1]]
        with self.timers("select.verify"):
            s, T = self._match(q_tok, q_kp, d_tok, d_kp, shift, cfg)       # p_d = T p_q
        if self.cc.ratio == "query" or s == 0.0:
            return s
        with self.timers("select.mutual"):
            return mutual_ratio(np.asarray(q_kp.p), np.asarray(d_kp.p), np.asarray(T),
                                RATIO_RADIUS * cfg.inlier_dist_thresh, self._tree(*q), self._tree(*d))

    @staticmethod
    def _tree(side: Side, k: int) -> cKDTree:
        """Keyframe ``k``'s keypoints' KD-tree, in its own frame, built once."""
        kp = side.kf[k][0]
        e = side.trees.get(k)
        if e is None or e[0] is not kp:
            e = side.trees[k] = (kp, cKDTree(np.asarray(kp.p)))
        return e[1]

    @staticmethod
    def _beam(db: InLiER_Matcher, tok: InLiER_Tokens, ids: List[int]) -> np.ndarray:
        """BEAM of ``tok`` against database entries ``ids``, in their order; 0 where BEAM gives none."""
        out = np.zeros(len(ids))
        if ids and len(tok):
            db.finalize(verbose=False)
            res = db.beam_score(tok, ids, topk=len(ids), verbose=False)
            at = {k: i for i, k in enumerate(ids)}
            for k, sc in zip(res.ids, res.scores):
                out[at[k]] = sc
        return out

    def _match(self, q_tok, q_kp, d_tok, d_kp, shift, config=None) -> Tuple[float, np.ndarray]:
        v = self.side[self.names[0]].db.verify(q_tok, q_kp, d_tok, d_kp, azimuth_shift=shift,
                                               config=self._verify if config is None else config, verbose=False)
        return (float(v.keypoint_inlier_ratio) if v.success else 0.0), v.T_sensor
