#!/bin/sh
# kcbench: measure a GGUF model with llama.cpp's llama-bench, save the result as JSON, and offer to share it on kextcache.com.
# SPDX-License-Identifier: MIT. Copyright (c) 2026 kextcache.com
#
#   kcbench [-y | -n] model.gguf    run the benchmark, save kcbench-<model>-<time>.json here, then ask before uploading
#   kcbench upload file.json        upload a saved run
#
# -y uploads without asking, -n never uploads. Set LLAMA_BENCH=/path/to/llama-bench if it isn't on your PATH.
# Every run uses the same settings, so results compare: all layers on the GPU, flash attention on, a 512-token prompt and
# 128 generated tokens, at 0 and 4,096 tokens of context, 3 repetitions each. Linux and macOS. Format: schema.json.
set -eu
VERSION=0.1.0
API=${KC_API:-https://comments.kextcache.com}
LB=${LLAMA_BENCH:-llama-bench}

die() { echo "kcbench: $*" >&2; exit 1; }
esc() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g' | tr -d '\000-\037'; } # the inside of a JSON string

upload() {
  command -v curl >/dev/null || die "curl is needed to upload"
  resp=$(mktemp)
  code=$(curl -sS -o "$resp" -w '%{http_code}' -H 'content-type: application/json' --data-binary @"$1" "$API/runs/new") \
    || { rm -f "$resp"; die "could not reach $API. The run is still in $1"; }
  cat "$resp"; echo; rm -f "$resp"
  [ "$code" = 201 ] || die "the upload was refused (HTTP $code). The run is still in $1"
}

mode=ask
case ${1:-} in
  upload) [ $# -eq 2 ] && [ -f "$2" ] || die "usage: kcbench upload file.json"; upload "$2"; exit 0 ;;
  -y) mode=yes; shift ;;
  -n) mode=no; shift ;;
esac
[ $# -eq 1 ] && [ -f "$1" ] || die "usage: kcbench [-y | -n] model.gguf, or kcbench upload file.json"
model=$1
case $model in *.gguf) ;; *) die "$model is not a .gguf file" ;; esac
command -v "$LB" >/dev/null 2>&1 || die "llama-bench not found: install llama.cpp, or set LLAMA_BENCH=/path/to/llama-bench"

case $(uname -s) in
  Linux)
    os=linux unified=false
    mem=$(awk '/^MemTotal:/ {print int($2 / 1024)}' /proc/meminfo)
    # The largest GPU's memory in MiB, from nvidia-smi or amdgpu's sysfs; blank when neither is there.
    vram=$({ nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null || true
      for f in /sys/class/drm/card*/device/mem_info_vram_total; do [ -r "$f" ] && echo $(($(cat "$f") / 1048576)); done
    } | awk '$1 + 0 > m {m = $1 + 0} END {if (m) print m}') ;;
  Darwin)
    os=macos vram=
    mem=$(($(sysctl -n hw.memsize) / 1048576))
    if [ "$(uname -m)" = arm64 ]; then unified=true; else unified=false; fi ;;
  *) die "kcbench runs on Linux and macOS" ;;
esac

name=$(basename "$model")
echo "kcbench: hashing $name"
sha=$({ sha256sum "$model" 2>/dev/null || shasum -a 256 "$model"; } | cut -d' ' -f1)
[ ${#sha} -eq 64 ] || die "could not hash $model"

raw=$(mktemp)
trap 'rm -f "$raw"' EXIT
echo "kcbench: running llama-bench, which takes a few minutes"
"$LB" -m "$model" -ngl 99 -fa 1 -p 512 -n 128 -d 0,4096 -r 3 -o json -oe md >"$raw" \
  || die "llama-bench failed (see above). If the model is larger than your GPU's memory, try a smaller quant"

out=kcbench-${name%.gguf}-$(date -u +%Y%m%dT%H%M%SZ).json
{
  printf '{\n  "schema": "kcbench/0",\n  "client": "kcbench %s",\n' "$VERSION"
  printf '  "system": { "os": "%s", "arch": "%s", "mem_mib": %s, "vram_mib": %s, "unified_memory": %s },\n' \
    "$os" "$(esc "$(uname -m)")" "$mem" "${vram:-null}" "$unified"
  printf '  "model": { "file": "%s", "sha256": "%s" },\n  "results": ' "$(esc "$name")" "$sha"
  sed 's|\("model_filename": "\)[^"]*/|\1|' "$raw" # llama-bench's JSON unchanged, minus the model's folder
  printf '}\n'
} >"$out"
echo
echo "Saved $out. It holds the OS, the CPU and GPU names, RAM and VRAM sizes, the llama.cpp build and settings,"
echo "the model's file name and sha256, and the timings above. It has no user name, host name or folder."

case $mode in
  yes) upload "$out" ;;
  no) ;;
  ask)
    if [ -t 0 ]; then
      printf 'Share it on kextcache.com? Runs are reviewed first, then published under CC BY 4.0. [y/N] '
      read -r a || a=
      case $a in [yY]*) upload "$out" ;; *) echo "Not uploaded. To share it later: kcbench upload $out" ;; esac
    else
      echo "Not uploaded (no terminal to ask). To share it: kcbench upload $out"
    fi ;;
esac
