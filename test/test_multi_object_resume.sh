#!/usr/bin/env bash
# Run with bash test/test_multi_object_resume.sh OPENLPT TEST_INPUTS WORK_PARENT [LOADER]
set -euo pipefail
binary=$(realpath "${1:?path to the native OpenLPT executable}")
command=("$binary")
if [[ -n ${4:-} ]]; then command=("$(realpath "$4")" "$binary"); fi
fixtures=$(realpath "${2:?path to test/inputs with test_STB and test_STB_Bubble}")
work=$(mktemp -d "$(realpath "${3:?existing output directory}")/multi-object-resume.XXXXXX")
echo "Backend logs and checkpoints: $work"
cd "$work"

fixture=$fixtures/test_STB_Bubble
cp -r "$fixture/camFile" .
cp "$fixture/bubbleConfig.txt" "$fixtures/test_STB/tracerConfig.txt" .
# Keep real detection and shaking, but avoid repeated reconstruction passes.
sed -i -E '/# No\. of IPR loop|# No\. of Shake loop/s/^[0-9]+/1/;
           /# number of reduced camera/s/^[0-9]+/0/;
           /# [xyz]grid/s/^[0-9]+/11/' bubbleConfig.txt tracerConfig.txt
sed -i -E '/# 2D particle finder threshold/s/^[0-9]+/140/' tracerConfig.txt
mkdir imgFile
for cam in 1 2 3 4; do
  # Frame 499 is the first safe pause. Frame 500 emits a checkpoint in every run.
  # Shift five real consecutive images without duplicating the TIFF files.
  awk -v root="$fixture/" 'NR == 1 {for (i = 0; i < 496; i++) print root $0}
      NR <= 5 {print root $0}' "$fixture/imgFile/cam${cam}ImageNames.txt" \
    | tr -d '\r' > "imgFile/cam${cam}ImageNames.txt"
done

write_config() {
  local output=$1 load_flag=$2 checkpoint=${3:-}
  cat > "$output.txt" <<EOF
496,500
1
4
4
camFile/cam1.txt,255
camFile/cam2.txt,255
camFile/cam3.txt,255
camFile/cam4.txt,255
imgFile/cam1ImageNames.txt
imgFile/cam2ImageNames.txt
imgFile/cam3ImageNames.txt
imgFile/cam4ImageNames.txt
-20,20,-20,20,-20,20
0.04
$output/
Tracer,Bubble
tracerConfig.txt
bubbleConfig.txt
$load_flag
$checkpoint
EOF
}

run_backend() {
  echo "Running $1"
  if ! "${command[@]}" "$1.txt" > "$1.log" 2>&1; then
    tail -n 35 "$1.log" >&2
    return 1
  fi
}

write_config uninterrupted 0,-1
run_backend uninterrupted
mkdir paused
touch paused/.openlpt_pause_requested
write_config paused 0,-1
run_backend paused
grep -q 'OPENLPT_PAUSED frame=499' paused.log
checkpoint=paused/Checkpoints
test ! -e "$checkpoint/object_0/frame_499/BubbleRefExact.bin"
test -s "$checkpoint/object_1/frame_499/BubbleRefExact.bin"

for variant in with_slash without_slash; do
  cp -r paused "$variant"
  resume_dir="$variant/Checkpoints/object_0/frame_499"
  if [[ $variant == with_slash ]]; then resume_dir+=/; fi
  write_config "$variant" 1,499 "$resume_dir"
  run_backend "$variant"
  for group in object_0 object_1; do
    expected="uninterrupted/Checkpoints/$group/frame_500"
    actual="$variant/Checkpoints/$group/frame_500"
    test -s "$expected/CheckpointComplete.txt"
    awk 'END {exit !(NR > 1)}' "$expected/LongTrackActive_500.csv"
    diff -qr "$expected" "$actual"
  done
  diff -qr --exclude=Checkpoints uninterrupted "$variant"
  echo "PASS $variant: both groups' frame-500 checkpoints and scientific outputs match byte-for-byte"
done
