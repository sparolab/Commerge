"""Commerge++: communication-efficient multi-robot map merging, online.

CoMMerge's selection of the few keyframe pairs worth registering, taken region by region as the robots go
(:mod:`commergepp.selection`), each region registered once into a hypothesis with a scaled registration
covariance (:mod:`commergepp.covariance`), PCM until a robot joins (:mod:`commergepp.hypothesis`), and one
anchor pose graph over every robot (:mod:`commergepp.graph`); :class:`commergepp.OnlineMerger` runs it.
A host system plugs in its own affinity and registration, or subclasses :class:`OnlineMerger`."""
from commergepp.config import BackendConfig, CommergeConfig, CommergeppConfig, CrossVerifyConfig, JoinConfig
from commergepp.covariance import hessian_cov, kabsch
from commergepp.graph import AnchoredBetween, MultiGraph
from commergepp.hypothesis import Cross, agrees, consistent, fit, max_clique, span
from commergepp.merger import OnlineMerger, Pair, Robot, pair_regions
from commergepp.selection import SOLVERS, Region, check_solver, cuts, mewc, regions, select, tiled

__version__ = "0.2.0"

__all__ = ["SOLVERS", "AnchoredBetween", "BackendConfig", "CommergeConfig", "CommergeppConfig", "Cross", "CrossVerifyConfig",
           "JoinConfig", "MultiGraph", "OnlineMerger", "Pair", "Region", "Robot", "agrees", "check_solver", "consistent", "cuts", "fit",
           "hessian_cov", "kabsch", "max_clique", "mewc", "pair_regions", "regions", "select", "span", "tiled"]
