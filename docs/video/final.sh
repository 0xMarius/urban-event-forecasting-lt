#!/usr/bin/env bash
# Renders every part of the term paper video at 1080p60 in parallel, then joins them with chapter marks and adds the voice (run tts.py first if captions changed).
# final.sh            everything
# final.sh C9 C10     only these parts again, then join
cd "$(dirname "$0")"
source ./env.sh
mkdir -p work out
OUT=out/term_paper_explainer.mp4
PARTS=(Intro P1 P2 P3 P4 P5 P6 P7 Outro)
TITLES=("Intro" "1 Four open datasets" "2 How the forecasts were tested" "3 Three kinds of models" "4 Results" "5 Further ahead" "6 Why neural networks failed" "7 Weather" "Conclusions")
file() { case $1 in Intro|P1) echo ch_data;; P2|P3) echo ch_method;; P4|P5) echo ch_results;; *) echo ch_why;; esac; }
one() {
  for try in 1 2; do
    "$PYM" -W ignore -m manim -r 1920,1080 --fps 60 --disable_caching --media_dir "media_final/$1" "$(file "$1").py" "$1" > "work/final_$1.log" 2>&1 && { echo "$1 done"; return; }
  done
  echo "$1 FAILED"; touch work/failed
}
# JOBS: how many parts run at once. Each needs 1-2 GB; nine at once ran out of memory.
export -f one file
rm -f work/failed
ORDER=(P4 P1 P6 P2 P3 P5 P7 Outro Intro)
printf '%s\n' "${@:-${ORDER[@]}}" | xargs -P "${JOBS:-2}" -I{} bash -c 'one {}'
[ -f work/failed ] && { echo "not joined, because a part failed"; exit 1; }
: > work/list.txt
MIX=()
echo ";FFMETADATA1" > work/chapters.txt
t=0
for i in "${!PARTS[@]}"; do
  c=${PARTS[$i]}
  v="media_final/$c/videos/$(file "$c")/1080p60/$c.mp4"
  [ -f "$v" ] || { echo "missing $v"; exit 1; }
  echo "file '../$v'" >> work/list.txt
  MIX+=("$c=$v")
  d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$v" | tr -d '\r')
  e=$(awk "BEGIN{print int(($t+$d)*1000)}"); s=$(awk "BEGIN{print int($t*1000)}")
  printf '[CHAPTER]\nTIMEBASE=1/1000\nSTART=%s\nEND=%s\ntitle=%s\n' "$s" "$e" "${TITLES[$i]}" >> work/chapters.txt
  t=$(awk "BEGIN{print $t+$d}")
done
ffmpeg -y -v error -f concat -safe 0 -i work/list.txt -i work/chapters.txt -map 0:v -map_metadata 1 -map_chapters 1 -c copy work/final_silent.mp4 && "$PYM" mux.py work/final_silent.mp4 "$OUT" 60 "${MIX[@]}" || exit 1
ffprobe -v error -show_entries format=duration,size -show_entries stream=codec_name,width,height,r_frame_rate,pix_fmt -of default=nw=1 "$OUT"
