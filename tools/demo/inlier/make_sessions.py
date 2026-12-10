"""HeLiPR with InLiER: robots from sessions of one location, each with its own LiDAR (Roundabout01's Ouster,
Roundabout02's Aeva, Roundabout03's Avia). Each keyframe is an InLiER submap -- ``--n-scans`` scans accumulated in the
frame of the first, one every ``--stride`` scans -- encoded by ``inlier encode``; each robot's affinity with robot a is
InLiER's retrieval (MINT shortlist, BEAM, verification of the best ``verify_topv``) at the verified pairs' keypoint
inlier ratio, 0 elsewhere. InLiER as it ships: its default configuration for any pair of LiDARs. Keyframe poses:
HeLiPR's LiDAR_GT as released, each robot in its own frame (its first keyframe's, gravity-aligned). Commerge merges two robots at a
time, so each other robot is merged into a's frame on its own.

    python make_sessions.py --out runs/inlier --robot <HeLiPR>/Roundabout01/Undistorted/Ouster \
        --robot <HeLiPR>/Roundabout02/Undistorted/Aeva --robot <HeLiPR>/Roundabout03/Undistorted/Avia
    commerge runs/inlier/robot_a runs/inlier/robot_b --affinity runs/inlier/affinity_ab.npy --threshold T --min-area 20 \
        --registration pairs --policy all --out runs/inlier/merged_ab \
        --gt-a runs/inlier/robot_a/gt_poses.txt --gt-b runs/inlier/robot_b/gt_poses.txt      # and the same for c

HeLiPR's layout: ``<Seq>/Undistorted/<Sensor>/<t_ns>.bin`` (float32 x y z i, the HeLiPR toolbox's undistorted
scans) and ``<Seq>/LiDAR_GT/<Sensor>_gt.txt`` (t_ns x y z qx qy qz qw). The GT has its own stamps, a few ms off the
scans' and with a few gaps, so each scan's pose is interpolated between the GT poses either side; scans outside the
GT's span are dropped."""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import interpolate_poses, report_affinity, write_session  # noqa: E402

#: submaps per `inlier encode` call (it holds their clouds in memory together: ~100 MB each for an Ouster)
CHUNK = 50

def read_gt(path: Path):
    """HeLiPR ``<Sensor>_gt.txt`` (t_ns x y z qx qy qz qw): stamps (s) and (n, 4, 4) poses."""
    A = np.loadtxt(path, dtype=np.float64, ndmin=2)
    T = np.tile(np.eye(4), (len(A), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(A[:, 4:8]).as_matrix()
    T[:, :3, 3] = A[:, 1:4]
    return A[:, 0] * 1e-9, T


def points(root: Path, scans: list, n: int = 2048, rmax: float = 60.0) -> None:
    """A few of each keyframe's scan points (sensor frame), for the map drawings of make_gif.py."""
    out = root / "points"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    for k, s in enumerate(scans):
        q = np.fromfile(s, dtype=np.float32).reshape(-1, 4)[:, :3]
        q = q[np.isfinite(q).all(1) & (np.linalg.norm(q[:, :2], axis=1) < rmax)]
        np.save(out / f"{k:06d}.npy", q[rng.choice(len(q), min(n, len(q)), replace=False)])


def robot(spec: str, root: Path, a) -> list:
    """One robot's session; its keyframes' InLiER encodings, ``(keypoints, tokens)`` in order."""
    from inlier import InLiER_Keypoints, InLiER_Tokens

    seq, _, frames = spec.partition(":")
    seq = Path(seq).expanduser()
    scans = sorted(seq.glob("*.bin"), key=lambda p: (len(p.stem), p.stem))
    if not scans:
        raise SystemExit(f"{seq}: no .bin scans")
    t = np.array([int(p.stem) for p in scans], dtype=np.float64) * 1e-9
    tg, Tg = read_gt(seq.parents[1] / "LiDAR_GT" / f"{seq.name}_gt.txt")
    T = interpolate_poses(t, tg, Tg)

    keep = np.flatnonzero((t >= tg[0]) & (t <= tg[-1]))
    if frames:
        lo, _, hi = frames.partition("-")
        keep = keep[(keep >= int(lo or 0)) & (keep <= (int(hi) if hi else len(scans)))]
    scans, t, T = [scans[i] for i in keep], t[keep], T[keep]

    # InLiER's generic layout, which `inlier encode` accumulates submaps from
    lay = root / "inlier"
    (lay / "scans").mkdir(parents=True, exist_ok=True)
    for old in (lay / "scans").iterdir():
        old.unlink()
    for i, s in enumerate(scans):
        (lay / "scans" / f"{i:06d}.bin").symlink_to(s.resolve())
    np.savetxt(lay / "poses_kitti.txt", T[:, :3, :4].reshape(len(T), 12), fmt="%.9f")

    kf = np.arange(0, len(scans), a.stride)            # InLiER's windows: the first scan of each is its keyframe
    sel = [0]                                          # the keyframes kept: a.min_move apart (a stopped car adds none)
    for i in range(1, len(kf)):
        if np.linalg.norm(T[kf[i], :2, 3] - T[kf[sel[-1]], :2, 3]) >= a.min_move:
            sel.append(i)
    ks = kf[sel]
    F = np.eye(4)                                      # the robot's frame: its first keyframe, gravity-aligned (yaw only)
    F[:3, :3] = Rotation.from_euler("z", Rotation.from_matrix(T[ks[0], :3, :3]).as_euler("ZYX")[0]).as_matrix()
    F[:3, 3] = T[ks[0], :3, 3]
    write_session(root, T[ks], times=t[ks], frames=[scans[k].name for k in ks], move=np.linalg.inv(F))
    print(f"{seq}: {len(scans)} scans -> {len(kf)} submaps, {len(ks)} keyframes {a.min_move} m apart", flush=True)
    points(root, [scans[k] for k in ks])

    enc = root / "InLiERs"
    first = enc / "submap_00000.npz"
    if first.exists():                                 # encodings of another --n-scans / --stride: start over
        with np.load(first) as z:
            if (int(z["n_scans"]), int(z["stride"])) != (a.n_scans, a.stride):
                for f in enc.glob("submap_*.npz"):
                    f.unlink()
    for lo in range(0, len(kf), CHUNK):                # `inlier encode` loads all its submaps first: a chunk at a time
        hi = min(lo + CHUNK, len(kf))
        if all((enc / f"submap_{i:05d}.npz").exists() for i in range(lo, hi)):
            continue
        print(f"  encoding submaps {lo}-{hi - 1} of {len(kf)}", flush=True)
        subprocess.run([sys.executable, "-m", "inlier.cli.main", "-q", "encode", "--dataset-type", "generic",
                        "--dataset", str(lay), "--n-scans", str(a.n_scans), "--stride", str(a.stride),
                        "--range", f"{lo}:{hi}", "-o", str(enc)], check=True)
    E = []
    for i in sel:
        with np.load(enc / f"submap_{i:05d}.npz") as z:  # closed at once: thousands of submaps
            E.append((InLiER_Keypoints(p=z["kp_sensor"], T_ground=z["T_ground"]),
                      InLiER_Tokens(token_id=z["token_id"])))
    return E


def affinity(A: list, B: list, score: str = "inlier") -> np.ndarray:
    """Each of B's keyframes queries A's as InLiER retrieves; a verified pair scores its keypoint inlier ratio
    (``score="beam"``: BEAM's top candidates score their BEAM score, nothing verified)."""
    from inlier import InLiER_Matcher
    from inlier.config import load, resolve

    r = resolve(load(None), mode="eval")
    m = InLiER_Matcher(r.inlier, r.shortlist, r.beam, verify_config=r.verify)
    for i, (_, tok) in enumerate(A):
        m.add(i, tok)
    m.finalize(verbose=False)
    S = np.zeros((len(A), len(B)), dtype=np.float32)
    for j, (kp, tok) in enumerate(B):
        sl = m.shortlist(tok, verbose=False)
        if not sl.ids:
            continue
        beam = m.beam_score(tok, sl.ids, verbose=False)
        if score == "beam":
            S[beam.ids, j] = beam.scores
            continue
        for i, shift in list(zip(beam.ids, beam.best_shifts))[:r.verify_topv]:
            v = m.verify(tok, kp, A[i][1], A[i][0], azimuth_shift=shift, verbose=False)
            if v.success:
                S[i, j] = v.keypoint_inlier_ratio
    return S


def gt_of(session: Path) -> np.ndarray:
    P = np.loadtxt(session / "gt_poses.txt", ndmin=2).reshape(-1, 3, 4)
    return np.concatenate([P, np.tile([[[0.0, 0, 0, 1]]], (len(P), 1, 1))], axis=1)


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--robot", action="append", required=True, metavar="SEQ[:FIRST-LAST]",
               help="once per robot, a, b, c, ... in order: <HeLiPR>/<Seq>/Undistorted/<Sensor>; a's frame is the map")
p.add_argument("--out", required=True)
p.add_argument("--n-scans", type=int, default=10, help="scans per submap")
p.add_argument("--stride", type=int, default=5, help="scans between submaps")
p.add_argument("--min-move", type=float, default=0.5, help="keyframes at least this far apart (m)")
p.add_argument("--score", choices=("inlier", "beam"), default="inlier",
               help="affinity: verified keypoint inlier ratio, or BEAM's score (affinity_beam_a<x>.npy)")
a = p.parse_args()
if len(a.robot) < 2:
    raise SystemExit("two robots at least: --robot A --robot B [--robot C ...]")

out = Path(a.out)
names = "abcdefghijklmnopqrstuvwxyz"[:len(a.robot)]
E = {x: robot(spec, out / f"robot_{x}", a) for x, spec in zip(names, a.robot)}
for x in names[1:]:                                    # every robot against a, whose frame is the map
    S = affinity(E["a"], E[x], a.score)
    f = out / ("affinity_" + ("beam_" if a.score == "beam" else "") + f"a{x}.npy")
    np.save(f, S)
    nz = S[S > 0]
    print(f"a x {x}: affinity {S.shape} -> {f}: {len(nz)} scored pairs"
          + (f", score p50 {np.median(nz):.3f}, p99 {np.percentile(nz, 99):.3f}" if len(nz) else ""))
    report_affinity(S, gt_of(out / "robot_a"), gt_of(out / f"robot_{x}"))
