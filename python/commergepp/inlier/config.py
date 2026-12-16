"""The InLiER server's settings, read from the run's YAML (one file for robots and server, as inlierpp-stage1's):

* ``commergepp`` -- :class:`commergepp.CommergeppConfig`, checked as stage1 checked it;
* ``inlierpp.inlier`` -- the robots' InLiER config (InLiER's own format over its ``default.yaml``): the token
  layout, and the shortlist / BEAM / verify the server scores with;
* ``inlierpp.descriptor.r`` -- the robots' descriptor cylinder, for :class:`Tracks`' reach;
* ``uplink`` -- ``incremental`` and ``residual_bits``, which the stream key carries;
* ``sensors.<sensor>`` -- merged over the rest, for the sensor given."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import yaml
from inlier.config import DEFAULT_CONFIG_PATH as INLIER_DEFAULT_PATH
from inlier.config import ResolvedConfig, deep_merge, resolve

from commergepp.config import BackendConfig, CommergeConfig, CommergeppConfig, CrossVerifyConfig, JoinConfig
from commergepp.inlier.protocol import stream_key

__all__ = ["InlierServerConfig", "load"]


@dataclass
class InlierServerConfig:
    commergepp: CommergeppConfig
    inlier: ResolvedConfig              # the robots' InLiER, resolved (deploy)
    residual_bits: int = 4
    incremental: bool = True
    r: float = 0.0                      # m: the robots' descriptor cylinder (inlierpp.descriptor.r)

    @property
    def key(self) -> int:
        """The stream key a robot on this config sends."""
        return stream_key(self.residual_bits, self.incremental, self.inlier.inlier)


def load(path: Union[str, Path], sensor: Optional[str] = None) -> InlierServerConfig:
    """The run YAML at ``path``, ``sensors.<sensor>`` merged over it when given, checked."""
    p = Path(path).expanduser()
    data = yaml.safe_load(p.read_text()) or {}
    sensors = data.pop("sensors", None) or {}
    over = (sensors.get(sensor) or {}) if sensor else {}
    data = deep_merge(data, over) if over else data
    sub = lambda sec, name: ((data.get(sec) or {}).get(name) or {})   # noqa: E731

    up = data.get("uplink") or {}
    bits, incremental = int(up.get("residual_bits", 4)), bool(up.get("incremental", True))
    if not 0 <= bits <= 8:
        raise ValueError(f"{p}: uplink.residual_bits is 0-8")
    select = (data.get("commergepp") or {}).get("select", CommergeppConfig.select)
    if select != "commerge":
        raise ValueError(f"{p}: commergepp.inlier runs commergepp.select commerge only, not {select!r}")
    jc = JoinConfig(**sub("commergepp", "join"))
    if jc.min_clique < 2 or jc.min_span < 0 or jc.max_span < 0 or jc.pcm_chi2 <= 0 or jc.graph_chi2 <= 0:
        raise ValueError(f"{p}: commergepp.join needs min_clique >= 2, min_span >= 0, max_span >= 0, pcm_chi2 > 0, "
                         f"graph_chi2 > 0")
    vc = CrossVerifyConfig(**sub("commergepp", "verify"))
    cc = CommergeConfig(**sub("commergepp", "commerge"))
    if cc.normalize is None:                            # stage1's rule: z for raw BEAM only
        cc.normalize = "z" if cc.affinity == "beam" else "none"
    if (not (0 < cc.threshold <= 1 or (cc.normalize == "z" and cc.threshold > 0)) or cc.normalize not in ("none", "z")
            or cc.min_entries < 1 or cc.min_area < 1 or cc.regions < 0 or cc.consistency <= 0
            or cc.rotation <= 0 or not 0 < cc.fit <= 1 or cc.time_limit < 0 or cc.every < 1 or cc.max_edges < 0
            or cc.affinity not in ("beam", "beam_shortlist", "ratio")
            or not 0 < cc.shortlist_pct <= 1 or (cc.shortlist_topk is not None and cc.shortlist_topk < 1)
            or cc.beam_topk < 1 or cc.ratio not in ("mutual", "query")
            or cc.fit_score not in ("mutual", "query") or cc.rotation_gate not in ("none", "relative")):
        raise ValueError(f"{p}: commergepp.commerge needs 0 < threshold <= 1, min_area >= 1, regions >= 0, "
                         f"consistency > 0, rotation > 0, 0 < fit <= 1, time_limit >= 0, every >= 1, "
                         f"max_edges >= 0, affinity beam, beam_shortlist or ratio (mint is not online), "
                         f"0 < shortlist_pct <= 1, shortlist_topk null or >= 1, beam_topk >= 1, ratio mutual or query, "
                         f"fit_score mutual or query, rotation_gate none or relative")
    if cc.normalize == "z" and cc.affinity in ("beam_shortlist", "ratio"):
        # a shortlist leaves most cells 0: every kept cell sits several z above its row and column
        raise ValueError(f"{p}: commerge.normalize z passes every shortlisted cell of affinity {cc.affinity}; "
                         f"use normalize none (or affinity beam for z)")
    bc = BackendConfig(**sub("commergepp", "backend"))
    if min(bc.odom_rot, bc.odom_trans, bc.loop_rot, bc.loop_trans, bc.cross_rot, bc.cross_trans) <= 0:
        raise ValueError(f"{p}: commergepp.backend needs every sigma > 0")
    if bc.factorization not in ("cholesky", "qr"):
        raise ValueError(f"{p}: commergepp.backend.factorization must be cholesky or qr")

    ic = resolve(deep_merge(yaml.safe_load(INLIER_DEFAULT_PATH.read_text()), sub("inlierpp", "inlier")), mode="deploy")
    r = sub("inlierpp", "descriptor").get("r")
    r = float(min(ic.inlier.r_max, ic.inlier.xy_max)) if r is None else float(r)
    if vc.inlier_dist is None:
        vc.inlier_dist = float(ic.inlier.cell_size)
    if min(vc.inlier_dist, vc.threshold, 1.0 if vc.fit_dist is None else vc.fit_dist) <= 0 or r <= 0:
        raise ValueError(f"{p}: commergepp.verify needs inlier_dist, threshold (and fit_dist) > 0; "
                         f"inlierpp.descriptor.r > 0")
    return InlierServerConfig(CommergeppConfig(select, jc, vc, cc, bc), ic, bits, incremental, r)
