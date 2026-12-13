#!/usr/bin/env bash
# kextcache local-LLM bench. One GGUF at a time: download, verify sha256, run llama-bench
# fully offloaded (-ngl 99) at each context depth, append one CSV row per depth, delete the model.
# Usage: LLAMA_BIN=<dir with llama-bench> MACHINE=<label> bench.sh models.tsv out.csv
set -euo pipefail
# Linux only: without flock, sha256sum and /proc/meminfo every download would be logged as bad_hash.
[ -r /proc/meminfo ] && command -v flock sha256sum >/dev/null || { echo "bench.sh needs Linux (flock, sha256sum, /proc/meminfo)" >&2; exit 1; }
TSV=$1 OUT=$2
: "${LLAMA_BIN:?dir containing llama-bench}" "${MACHINE:?machine label}"
TUNING=${TUNING:-stock}
WORK=${WORK:-$HOME/kc-bench}
LOCK=${LOCK:-/tmp/kc-gpu.lock}
DEPTHS=${DEPTHS:-"0 4096"}
REPS=${REPS:-3}
FA=${FA:-1}
# Weights over 7 GiB leave no room for KV cache and compute buffers on an 8 GB card.
MAX_BYTES=${MAX_BYTES:-7516192768}
CARD=${CARD:-$(for c in /sys/class/drm/card*/device; do [ -f "$c/mem_info_vram_used" ] && echo "$c" && break; done)}
mkdir -p "$WORK/models" "$WORK/raw"
RAW=$WORK/raw

rd() { [ -n "$CARD" ] && echo $(( $(cat "$CARD/$1") / 1048576 )) || echo ""; }
swap_mib() { awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo; }

# Peak VRAM, GTT and swap while a run is in progress, sampled every 200 ms.
sampler() {
  local v=0 g=0 s=0 a b c
  while :; do
    a=$(rd mem_info_vram_used); b=$(rd mem_info_gtt_used); c=$(swap_mib)
    (( ${a:-0} > v )) && v=$a; (( ${b:-0} > g )) && g=$b; (( c > s )) && s=$c
    echo "$v $g $s" > "$1.tmp" && mv "$1.tmp" "$1"
    sleep 0.2
  done
}

row() { # emits one CSV row; every field arrives through the environment
  python3 - "$OUT" <<'PY'
import csv, json, os, sys
out = sys.argv[1]
cols = ("date machine gpu vram_total_mib backend llama_build tuning model repo file quant file_bytes sha256 "
        "params_b ngl flash_attn depth n_prompt n_gen reps pp_tps pp_sd tg_tps tg_sd ttft_ms "
        "vram_idle_mib vram_peak_mib gtt_idle_mib gtt_peak_mib swap_peak_mib status cmd").split()
e = os.environ
r = {c: e.get("R_" + c, "") for c in cols}
js = e.get("R_json")
if js and os.path.getsize(js):
    tests = json.load(open(js))
    for t in tests:
        k = "pp" if t["n_prompt"] and not t["n_gen"] else "tg"
        r[k + "_tps"] = round(t["avg_ts"], 2); r[k + "_sd"] = round(t["stddev_ts"], 2)
        if k == "pp": r["n_prompt"] = t["n_prompt"]
        else: r["n_gen"] = t["n_gen"]
    t = tests[0]
    r.update(llama_build=f'b{t.get("build_number")} ({t.get("build_commit")})', backend=t.get("backends"),
             gpu=t.get("gpu_info"), params_b=round(t["model_n_params"] / 1e9, 2),
             ngl=t["n_gpu_layers"], flash_attn=t["flash_attn"], depth=t["n_depth"])
    if r["pp_tps"]: r["ttft_ms"] = round(r["n_prompt"] / r["pp_tps"] * 1000)  # time to read the prompt at this depth
new = not os.path.exists(out) or not os.path.getsize(out)
with open(out, "a", newline="") as f:
    w = csv.DictWriter(f, cols)
    if new: w.writeheader()
    w.writerow(r)
PY
}

export R_machine=$MACHINE R_tuning=$TUNING R_reps=$REPS R_vram_total_mib=$(rd mem_info_vram_total)
grep -v '^#' "$TSV" | while IFS=$'\t' read -r label repo file quant; do
  [ -n "$label" ] || continue
  url="https://huggingface.co/$repo/resolve/main/$file"
  hdr=$(curl -fsSI "$url" | tr -d '\r') || true
  size=$(awk -F': ' 'tolower($1)=="x-linked-size"{print $2}' <<<"$hdr")
  sha=$(awk -F': ' 'tolower($1)=="x-linked-etag"{gsub(/"/,"",$2);print $2}' <<<"$hdr")
  export R_model=$label R_repo=$repo R_file=$file R_quant=$quant R_file_bytes=$size R_sha256=$sha R_json= R_depth= \
         R_date=$(date -u +%F) R_cmd= R_gpu= R_backend= R_llama_build= R_params_b= R_ngl= R_flash_attn= \
         R_vram_idle_mib= R_vram_peak_mib= R_gtt_idle_mib= R_gtt_peak_mib= R_swap_peak_mib=
  if [ -z "$sha" ]; then R_status=no_metadata row; echo "no metadata $file"; continue; fi
  if (( size > MAX_BYTES )); then R_status=skipped_too_big row; echo "skip $file ($size bytes)"; continue; fi
  m=$WORK/models/$file
  curl -fL --retry 3 -sS -o "$m" "$url" || { R_status=download_failed row; rm -f "$m"; continue; }
  if [ "$(sha256sum "$m" | cut -d' ' -f1)" != "$sha" ]; then R_status=bad_hash row; rm -f "$m"; continue; fi
  for d in $DEPTHS; do
    slug=${file%.gguf}-d$d
    cmd="llama-bench -m $file -ngl 99 -fa $FA -p 512 -n 128 -d $d -r $REPS -o json"
    (
      flock -w 21600 9
      export R_vram_idle_mib=$(rd mem_info_vram_used) R_gtt_idle_mib=$(rd mem_info_gtt_used)
      sampler "$RAW/$slug.peak" & sp=$!
      st=ok
      "$LLAMA_BIN/llama-bench" -m "$m" -ngl 99 -fa "$FA" -p 512 -n 128 -d "$d" -r "$REPS" -o json \
        < /dev/null > "$RAW/$slug.json" 2> "$RAW/$slug.log" || st=failed
      kill $sp; wait $sp 2>/dev/null || true
      read -r v g s < "$RAW/$slug.peak"
      [ $st = ok ] && export R_json=$RAW/$slug.json || export R_json= R_depth=$d
      R_status=$st R_cmd=$cmd R_vram_peak_mib=$v R_gtt_peak_mib=$g R_swap_peak_mib=$s row
      echo "$st $slug vram_peak=${v}MiB"
    ) 9>"$LOCK"
  done
  rm -f "$m"
done
