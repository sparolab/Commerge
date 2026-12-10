<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sparolab/Commerge/main/assets/commergepp_logo_dark.svg" />
    <img src="https://raw.githubusercontent.com/sparolab/Commerge/main/assets/commergepp_logo_light.svg" alt="Commerge++: online map merging with scaled covariances and an anchor pose graph" width="640" />
  </picture>
  <br />
  <a href="https://github.com/sparolab/Commerge/tree/commergepp"><img src="https://img.shields.io/badge/Python-3670A0?logo=python&logoColor=ffdd54" /></a>
  <a href="#package-prerequisites"><img src="https://img.shields.io/badge/MEWC-Gurobi%20%7C%20HiGHS-EE3524" /></a>
  <a href="#package-prerequisites"><img src="https://img.shields.io/badge/GTSAM-iSAM2-0B7285" /></a>
  <a href="https://github.com/sparolab/Commerge"><img src="https://img.shields.io/badge/built%20on-Commerge-D81B60" /></a>
  <br />
  <br /><br />
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sparolab/Commerge/main/assets/commergepp_pipeline_dark.svg" />
    <img src="https://raw.githubusercontent.com/sparolab/Commerge/main/assets/commergepp_pipeline_light.svg" alt="Commerge++ pipeline: robots stream keyframe poses and descriptors; the affinity is cut into max_span tiles and a region is taken once both robots leave it; its MEWC pairs are stacked into one submap per robot and registered once, giving T_AB with a scaled Hessian covariance; hypotheses wait in PCM until a consistent clique joins the robot; every robot sits on one anchor pose graph (iSAM2) with cross factors carrying their covariances" width="98%" />
  </picture>
</div>

______________________________________________________________________

[Commerge](https://github.com/sparolab/Commerge) merges two finished maps from a few scans. **Commerge++ merges while the robots are still moving**, and keeps every robot on one pose graph:

- :satellite: **Online regions**: the affinity grows a row or column per keyframe. It is cut into `max_span` tiles, and each tile's regions are taken as soon as both robots have left it.
- :gem: **One registration per region**: the MEWC pairs of a region are stacked into one submap per robot and registered once. That gives one hypothesis.
- :straight_ruler: **Scaled covariance**: each hypothesis carries the Hessian covariance of its own registration, `Σ = k · Σ_H` (`anchor_cov`, `anchor_cov_scale`), instead of fixed sigmas.
- :handshake: **PCM, then join**: hypotheses wait until `min_clique` of them agree over `min_span` m. Then the robot joins.
- :anchor: **Anchor pose graph**: one iSAM2 graph with one anchor per robot. Each later region is one more update, so it refines `T_AB` rather than resetting it.

______________________________________________________________________

## :package: Prerequisites

- **Python 3.9+** with [GTSAM](https://github.com/borglab/gtsam) (`pip install gtsam`) for the pose graph.
- A MEWC solver, set by `commerge.solver`:
  - `gurobi` (default, the paper's): **[Gurobi](https://www.gurobi.com/academia/academic-program-and-licenses/)**, free for academic use (`pip install gurobipy`, then `grbgetkey <key>`);
  - `highs`: SciPy's HiGHS (`scipy.optimize.milp`, SciPy ≥ 1.9), no licence. The same problem as a MILP; it picks the same clique as Gurobi on the tests.
- **Your own front end**: an affinity score between keyframes, and a registration of two submaps.

## :hammer_and_wrench: Installation

```bash
pip install "commergepp[gurobi] @ git+https://github.com/sparolab/Commerge.git@commergepp"   # or [highs]
# or from a clone of this branch:
git clone -b commergepp https://github.com/sparolab/Commerge.git commergepp && cd commergepp && pip install ".[gurobi]"
python -c "import commergepp; print(commergepp.__version__)"
```

## :rocket: Run

You give it the keyframes, their affinity, and one function that registers two submaps:

```python
from commergepp import CommergeppConfig, OnlineMerger

def register(ra, SA, rb, SB, a0, b0):
    """Robot ra's keyframes SA (anchored at a0) against rb's SB (at b0): (T, score, corr), p_a = T @ p_b.
    corr = dict(pb, qa, ka, kb) of the inlier pairs, for the scaled covariance; None without it."""
    ...

m = OnlineMerger("abc", CommergeppConfig(), register=register)
for r, k, T_ws, loops, scores in stream:     # as the keyframes come in
    m.keyframe(r, k, T_ws, loops)            # into the pose graph, with the robot's own closures
    m.observe(r, k, T_ws, scores)            # {other robot: scores vs its keyframes so far}
    m.step()
m.finish()

m.T("b")        # B's frame -> A's (None until B joins)
m.estimate      # (robot, keyframe) -> pose in A's frame
m.merges        # when and on which clique each robot joined
```

A runnable two-robot example: [`tests/test_commergepp_online.py`](tests/test_commergepp_online.py).

### Inside your own back end

Subclass `OnlineMerger` and override `_register` when registration needs your server's state:

```python
from commergepp import OnlineMerger

class Server(OnlineMerger):
    def __init__(self, robots, cfg):
        super().__init__(names, cfg.commergepp, sides=my_sides)   # objects with .X (poses) and .keys
    def _register(self, pair, SA, SB, a0, b0):                    # -> (Cross, submap sizes)
        ...
```

### With InLiER++

`commergepp.inlier` is the back end for [InLiER++](https://github.com/LTU-RAI/InLiERpp)'s robots. It reads their uplink payloads (PROTOCOL v1), scores the affinity with InLiER, and registers each region with InLiER plus ICP. Install it with `pip install "commergepp[inlier,highs]"` (InLiER >= 1.2.1).

```python
from commergepp.inlier import Server, load

cfg = load("run.yaml", sensor="Aeva")   # the run's YAML: commergepp, inlierpp.inlier, inlierpp.descriptor.r, uplink
srv = Server("ab", cfg)                 # each robot's stream key must equal cfg.key
srv.receive("a", payload)               # one keyframe payload, in the robot's order
srv.step()
srv.finish()
```

It supports `select: commerge` with `affinity` set to `beam`, `beam_shortlist` or `ratio`. On the same payloads it gives the same result, bit for bit, as inlierpp-stage1's server (b2fb9e4).

## :gear: Settings

`CommergeppConfig` has four sections: `join`, `verify`, `commerge` and `backend`. The ones that matter most:

| Setting | Default | What it does |
|---|---|---|
| `commerge.threshold`, `min_area` | 0.30, 6 | a region's cells and its size |
| `commerge.every` | 5 | keyframes between looks for regions |
| `join.max_span` | 0 | m per tile until a robot joins (0: whole regions) |
| `join.min_clique`, `min_span` | 3, 10 m | what a join needs |
| `commerge.anchor_cov`, `anchor_cov_scale` | off, 1 | the scaled covariance `Σ = k · Σ_H` |
| `backend.cross_rot`, `cross_trans` | 0.03 rad, 2 m | sigmas without a covariance |
| `commerge.solver` | gurobi | MEWC back end: `gurobi` \| `highs` (no licence); a missing back end is an error naming the other |

## :card_file_box: Modules

| Module | What it holds |
|---|---|
| `selection` | regions, `max_span` tiles, MEWC |
| `hypothesis` | `Cross`, PCM, max clique, join fit |
| `covariance` | `hessian_cov`, `kabsch` |
| `graph` | `MultiGraph`, `AnchoredBetween` (anchor pose graph) |
| `merger` | `OnlineMerger` |
| `config` | `CommergeppConfig` |
| `inlier` | InLiER++'s uplink: `Server`, `load`, the PROTOCOL v1 reader (`[inlier]` extra) |

## Citation

Commerge++ builds on Commerge. If you use it, please cite the [Commerge paper](https://arxiv.org/abs/2606.25386).

<details>
  <summary><strong>See bibtex</strong></summary>

```bibtex
@article{kim2026commerge,
  author  = {Kim, Hogyun and Choi, Jiwon and Kim, Juwon and Yang, Geonmo and Jeong, Seokhwan and Lim, Hyungtae and Cho, Younggun},
  title   = {Commerge: Communication-Efficient, Robust, and Fast LiDAR Map Merging Framework for Multi-Robot Coordination in Resource-Constrained Scenarios},
  journal = {International Journal of Robotics Research (IJRR)},
  year    = {2026}
}
```

</details>
