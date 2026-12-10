# Heterogeneous LiDARs with InLiER

<p align="center"><img src="demo.gif" alt="Commerge on HeLiPR Roundabout with InLiER and three LiDARs: robot B (Aeva, Roundabout02) merges into robot A's map (Ouster, Roundabout01), then robot C (Avia, Roundabout03) joins; each pass shows the InLiER affinity, steps (A)-(C) and the few keyframes exchanged" width="95%" /></p>

Three robots from three [HeLiPR](https://sites.google.com/view/heliprdataset) sessions, each with its own LiDAR: Roundabout01's Ouster (spinning, robot A, the map frame), Roundabout02's Aeva (FMCW, B) and Roundabout03's Avia (non-repetitive, C). The descriptor is [InLiER](https://github.com/LTU-RAI/InLiER) (`thirdparty/InLiER`), made for heterogeneous place recognition across LiDARs, with its default configuration. Each keyframe is an InLiER submap (10 scans, one every 5, keyframes at least 0.5 m apart), and each robot's affinity with A is InLiER's keypoint inlier ratio of the pairs its retrieval verifies, 0 elsewhere. InLiER retrieves in three stages (shortlist, BEAM rerank, verification of the top 20), so each of B's keyframes scores only the few of A's that pass verification (6–8 on average): the affinity is sparse. Keyframe poses: HeLiPR's `LiDAR_GT` as released, each robot in its own gravity-aligned frame. Commerge merges two robots at a time, so B and C are each merged into A's frame.

```bash
git submodule update --init tools/demo/inlier/thirdparty/InLiER
pip install "tools/demo/inlier/thirdparty/InLiER[eval]"   # Python 3.10+, builds its C++ core; [eval]: inlier encode's submaps
python tools/demo/inlier/make_sessions.py --out runs/inlier --robot <HeLiPR>/Roundabout01/Undistorted/Ouster \
    --robot <HeLiPR>/Roundabout02/Undistorted/Aeva --robot <HeLiPR>/Roundabout03/Undistorted/Avia
for x in b c; do
  commerge runs/inlier/robot_a runs/inlier/robot_$x --affinity runs/inlier/affinity_a$x.npy --threshold 0.3 --min-area 20 \
      --registration pairs --policy all --out runs/inlier/merged_a$x \
      --gt-a runs/inlier/robot_a/gt_poses.txt --gt-b runs/inlier/robot_$x/gt_poses.txt
done
bash tools/demo/inlier/make_gif.sh runs/inlier            # the GIF: B joins A, then C; [inlier|beam] [THRESHOLD] [MIN_AREA] [OUT]
```

```
[commerge] registered B to A from 222 selected pairs: RMS 2.56 m; vs ground truth: 1.45 m, 0.10 deg (B keyframes 0.78 m off on average)
[commerge] exchanged 157 A + 155 B keyframes (5.1 % of 6162, 30.0 KB of poses) from region(s) [0, 2, 4, ..., 74] of 75
[commerge] registered B to A from 156 selected pairs: RMS 3.41 m; vs ground truth: 0.41 m, 0.03 deg (B keyframes 0.35 m off on average)
[commerge] exchanged 126 A + 133 B keyframes (4.0 % of 6418, 24.9 KB of poses) from region(s) [2, 3, 4, ..., 73] of 74
```

B (Aeva) lands 0.78 m from ground truth on average and C (Avia) 0.35 m, each from about 5 % of the keyframes, as poses only (25–30 KB). `--registration pairs` fits yaw and translation, so each robot's frame is gravity-aligned (its first keyframe's position and yaw), as a robot with an IMU has it: a frame tilted by the car's roll and pitch at its first keyframe (0.6–1.8° here) would leave metres of height error over the 800 m map.

HeLiPR's layout: `<Seq>/Undistorted/<Sensor>/*.bin` (the [HeLiPR toolbox](https://github.com/minwoo0611/HeLiPR-Pointcloud-Toolbox)'s undistorted scans, float32 x y z i) and `<Seq>/LiDAR_GT/<Sensor>_gt.txt`. `make_sessions.py` prints the scored pairs' median and 99th percentile: `--threshold` sits among the higher ratios (p99 about 0.5 here). `--score beam` scores BEAM's top 20 instead, nothing verified (`affinity_beam_a<x>.npy`; `make_gif.sh runs/inlier beam`). `--robot` takes `SEQ:FIRST-LAST` for a stretch of a session; two robots or more.
