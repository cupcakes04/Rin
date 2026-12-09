#!/bin/bash
# Encode JRDB's per-camera JPG folders into one MP4 per camera, so Rin ingests them as videos (M8 step 1).
#
#   bash dev/scripts/encode_jrdb.sh [sequence ...]     # default: every sequence of the five cameras
#   CAMERAS="0 2" bash dev/scripts/encode_jrdb.sh      # only those cameras
#
# In:  workspace/media/jrdb/train_dataset_with_activity/images/image_<n>/<sequence>/NNNNNN.jpg
# Out: workspace/media/jrdb/mp4/<sequence>/image_<n>.mp4
# H.264 CRF 12 at JRDB's stated 15 fps, constant rate, full range like the JPGs (yuvj420p): on
# huang-lane image_0, PSNR against the JPGs 49.3 dB on average, 47.5 at worst, at 36% of their size.
# Skips a video already made; checks every video's frame count against its JPGs, and fails loudly.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SRC=$ROOT/workspace/media/jrdb/train_dataset_with_activity/images
DST=$ROOT/workspace/media/jrdb/mp4
CAMERAS=${CAMERAS:-"0 2 4 6 8"}
if [ $# -gt 0 ]; then SEQUENCES="$*"; else SEQUENCES=$(ls "$SRC/image_0"); fi

for seq in $SEQUENCES; do
  mkdir -p "$DST/$seq"
  for cam in $CAMERAS; do
    in="$SRC/image_$cam/$seq"
    out="$DST/$seq/image_$cam.mp4"
    n_jpg=$(find "$in" -maxdepth 1 -name '*.jpg' | wc -l)
    last=$(printf '%06d.jpg' $((n_jpg - 1)))
    [ -f "$in/$last" ] || { echo "ERROR: $in has $n_jpg JPGs but no $last: not numbered 0 .. n-1" >&2; exit 1; }
    if [ ! -f "$out" ]; then
      ffmpeg -hide_banner -loglevel error -nostdin -framerate 15 -i "$in/%06d.jpg" \
        -c:v libx264 -preset slow -crf 12 -pix_fmt yuvj420p -r 15 "$out.part.mp4"
      mv "$out.part.mp4" "$out"
    fi
    n_mp4=$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$out")
    [ "$n_mp4" = "$n_jpg" ] || { echo "ERROR: $out has $n_mp4 frames, its JPGs $n_jpg" >&2; exit 1; }
  done
  echo "RESULT $seq: cameras $CAMERAS, $n_jpg frames each"
done
