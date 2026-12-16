"""Commerge++'s settings: the join (PCM), the cross verify, CoMMerge's online selection and the anchor
pose graph.  A host system can keep them as one section of its own config."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

__all__ = ["BackendConfig", "CommergeConfig", "CommergeppConfig", "CrossVerifyConfig", "JoinConfig"]


@dataclass
class JoinConfig:
    min_clique: int = 3                 # pairwise-consistent hypotheses a robot joins on
    min_span: float = 10.0              # m their keyframes spread over, at least
    max_span: float = 0.0               # m of each robot's path: until both robots of a pair have joined, its
                                        # affinity is cut into tiles this long a side (CoMMerge), a region is one
                                        # tile's, taken once both robots left the tile (0, or both in: whole
                                        # regions, taken once neither robot is in them)
    pcm_chi2: float = 16.8              # consistency gate, chi^2 (6 dof, 0.99): PCM before the join and
                                        # the join's own check
    graph_chi2: float = 100.0           # after the join, the graph's gate on every hypothesis, chi^2 at
                                        # the same sigmas: a drifted graph is off by more than a match's noise


@dataclass
class CrossVerifyConfig:
    inlier_dist: Optional[float] = None  # m: the host's verification radius (None: the host's default)
    threshold: float = 0.30             # select all only: a verified match's score for a hypothesis
    fit_dist: Optional[float] = None    # m: the radius of a registration's fit (commerge.fit's share) and its
                                        # inlier pairs (None: the host's -- InLiER++: 0.5, inlier_dist at 0 bits)


@dataclass
class CommergeConfig:
    # affinity, shortlist_pct, shortlist_topk, beam_topk, ratio, fit_score: read by the host's front end (how it
    # scores the affinity and a registration), not by commergepp
    affinity: str = "ratio"             # the host's affinity mode (beam, mint, beam_shortlist, ratio)
    shortlist_pct: float = 0.20         # the host's retrieval shortlist, share of the other robot's keyframes
    shortlist_topk: Optional[int] = None  # ... or this many of them, in place of shortlist_pct
    beam_topk: int = 20                 # the host's top-k after the shortlist
    ratio: str = "mutual"               # the host's match score: mutual | query
    threshold: float = 0.30             # affinity a region's cells reach
    min_area: int = 6                   # keyframes^2: a region's bounding box, at least
    regions: int = 0                    # regions registered, at most (0: every one)
    every: int = 5                      # keyframes (all robots) between looks for closed regions
    consistency: float = 3.0            # m: two pairs' distance disagreement, at most
    rotation: float = 10.0              # deg: two pairs' relative-rotation disagreement, at most (rotation_gate relative)
    rotation_gate: str = "none"         # none: distance only | relative: and the relative rotation too, gated and
                                        # weighted (it drops junctions, where one robot turns and the other doesn't)
    max_edges: int = 200                # a region's cells into MEWC, at most (0: all)
    time_limit: float = 10.0            # s per MEWC solve (0: none)
    solver: str = "gurobi"              # MEWC back end: gurobi (the paper's; gurobipy + a licence) | highs (SciPy's
                                        # HiGHS, no licence; the same problem as a MILP)
    fit: float = 0.08                   # a registration's fit score for a hypothesis, at least
    fit_score: str = "query"            # the host's registration fit score: query | mutual
    pairwise: bool = False             # register every cell of a region, MEWC over their poses (PCM)
    split: int = -1                     # clique split: the region's one registration as one factor per clique cell
                                        # (a_i, b_j), T_ij = X_ai^-1 T_AB X_bj, at most this many cells, spread by
                                        # farthest-point sampling from the anchor cell (0: every cell; -1: off, one
                                        # anchor factor).  PCM, the join fit and the graph gate still see one hypothesis
    split_info: str = "clique"          # clique: each split factor's information / n (sigmas x sqrt(n)) -- n correlated
                                        # copies of one registration count once | none: each at full information
    cellwise: bool = False              # cell-wise split: each cell's T_ij from the registration's own inlier pairs whose
                                        # keyframes are that cell's (pooled over neighbours up to cell_window until
                                        # cell_min), Kabsch + one trim; rigid T_ij when degenerate or > 5 deg / 2 m off;
                                        # no factor for a cell short of cell_min.  Its noise: hessian_cov of its pairs
    cell_min: int = 30                  # correspondences a cell's estimate needs, at least
    cell_window: int = 3                # picked keyframes either side a cell may pool, at most
    anchor_cov: bool = False            # scaled covariance (with split -1): the region's anchor factor with
                                        # hessian_cov of the registration's inlier pairs as its noise
    anchor_neff_voxel: float = 0.0      # with anchor_cov: Sigma_H x n_corr / n_eff, n_eff = the A-side inlier points'
                                        # occupied voxels at this size [m] (0: off); n_eff < 6 -> default sigmas
    anchor_cov_scale: float = 1.0       # with anchor_cov: Sigma = k Sigma_H, k one global constant
    normalize: Optional[str] = None     # z: each cell's (row z + column z) / 2 over the pair's current affinity,
                                        # threshold in z units | none: the affinity as it is (None: z)
    min_entries: int = 20               # z: rows / columns score only once the pair has this many of each


@dataclass
class BackendConfig:
    odom_rot: float = 0.0005            # rad per m between the keyframes (at least 1 m)
    odom_trans: float = 0.005           # m per m
    loop_rot: float = 0.02              # a robot's own closure, Cauchy-robust
    loop_trans: float = 0.2
    cross_rot: float = 0.03             # a cross match, rad per axis; PCM's consistency gate too
    cross_trans: float = 2.0            # m
    factorization: str = "cholesky"     # iSAM2's: cholesky | qr (squares no condition number: long, lossy chains)


@dataclass
class CommergeppConfig:
    select: str = "commerge"            # how cross matches are found: commerge (online regions,
                                        # :mod:`commergepp.selection`) | all (the host verifies its own per keyframe)
    join: JoinConfig = field(default_factory=JoinConfig)
    verify: CrossVerifyConfig = field(default_factory=CrossVerifyConfig)
    commerge: CommergeConfig = field(default_factory=CommergeConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
