#!/usr/bin/env bash
# draft.sh FILE CLASS...  -> quick low-resolution renders, in parallel, plus a contact sheet every 4 s
cd "$(dirname "$0")"; source ./env.sh; mkdir -p work
f=$1; shift
for c in "$@"; do ( "$PYM" -W ignore -m manim -r ${RES:-1280,720} --fps 10 --media_dir media_draft/$c $f.py $c > work/$c.log 2>&1 || { echo "== $c FAILED"; grep -E "Error|error:|line [0-9]+ in|❱" work/$c.log | tail -12; } ) & done; wait
for c in "$@"; do v=$(ls -t media_draft/$c/videos/*/*/$c.mp4 | head -1); [ -n "$v" ] && { echo "$c $(ffprobe -v error -show_entries format=duration -of csv=p=0 $v) s"; rm -f work/${c}_s*.png; ffmpeg -y -v error -i $v -vf "fps=1/${STEP:-4},scale=640:-1,tile=3x6" work/${c}_s%d.png; }; done
