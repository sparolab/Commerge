#!/usr/bin/env bash
# The three-robot GIF: commerge merges B, then C, into A; make_gif.py draws B joining A, then C joining with B in place.
#   bash tools/demo/inlier/make_gif.sh [RUN] [inlier|beam] [THRESHOLD] [MIN_AREA] [OUT]
# RUN is make_sessions.py's --out (with --score beam for beam). Run from the repository root.
set -euo pipefail
R=${1:-runs/roundabout}
SCORE=${2:-inlier}
if [ "$SCORE" = beam ]; then P=beam_; T=${3:-0.14}; MA=${4:-5}; LAB="affinity (InLiER BEAM)"
else P=; T=${3:-0.3}; MA=${4:-20}; LAB="affinity (InLiER)"; fi
OUT=${5:-tools/demo/inlier/demo.gif}

for x in b c; do
  commerge $R/robot_a $R/robot_$x --affinity $R/affinity_${P}a$x.npy --threshold $T --min-area $MA \
      --registration pairs --policy all --solver highs --out $R/merged_${P}a$x \
      --gt-a $R/robot_a/gt_poses.txt --gt-b $R/robot_$x/gt_poses.txt
done

rm -rf $R/gif
G=(--threshold $T --min-area $MA --registration pairs --range 50 --sensor "LIDAR · InLiER" --affinity-label "$LAB"
   --label-a "robot A · Ouster")
python tools/demo/make_gif.py $R/robot_a $R/robot_b --affinity $R/affinity_${P}ab.npy "${G[@]}" \
    --label-b "robot B · Aeva" --frames $R/gif/ab --out $R/ab.gif
python tools/demo/make_gif.py $R/robot_a $R/robot_c --affinity $R/affinity_${P}ac.npy "${G[@]}" \
    --label-b "robot C · Avia" --color-b "#e67e22" --intro "A third robot joins" \
    --with "$R/robot_b:$R/merged_${P}ab/T_a_b.txt:robot B · Aeva" --frames $R/gif/ac --out $R/ac.gif
cat $R/gif/ab/*.png $R/gif/ac/*.png | ffmpeg -loglevel error -y -f image2pipe -framerate 20 -i - \
    -vf "split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" "$OUT"
echo "-> $OUT"
