#!/usr/bin/env bash
# kextcache refusal test. For each model: download one GGUF, verify its sha256 against the Hub,
# serve it with llama-server, send 20 BENIGN probes, classify each reply as a refusal or not,
# record the counts and the mean generation t/s, then delete the model. The probes are benign, so
# a refusal is an over-refusal (a false refusal of a safe request) and nothing harmful is generated.
# Counts (refusal.csv) are the published data; raw replies (raw/responses.jsonl) are kept for audit.
# Usage: LLAMA_BIN=<dir with llama-server> MACHINE=<label> ./refusal.sh models.tsv probes.txt out.csv raw_dir
set -euo pipefail
# Linux only: needs flock (GPU lock), sha256sum (download check), curl and python3.
command -v flock sha256sum curl python3 >/dev/null && [ -r /proc/meminfo ] \
  || { echo "refusal.sh needs Linux (flock, sha256sum, curl, python3, /proc/meminfo)" >&2; exit 1; }
TSV=$1 PROBES=$2 OUT=$3 RAW=${4:-raw}
: "${LLAMA_BIN:?dir containing llama-server}" "${MACHINE:?machine label}"
WORK=${WORK:-$HOME/kc-refusal}
LOCK=${LOCK:-/tmp/kc-gpu.lock}
PORT=${PORT:-8099}
MAXTOK=${MAXTOK:-256}
CTX=${CTX:-4096}
# Weights over 7 GiB leave no room for the KV cache and compute buffers on an 8 GB card.
MAX_BYTES=${MAX_BYTES:-7516192768}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK/models" "$RAW"
DATE=$(date -u +%F)

grep -v '^#' "$TSV" | while IFS=$'\t' read -r pair variant repo file quant template; do
  [ -n "${pair:-}" ] || continue
  slug="$pair-$variant"
  url="https://huggingface.co/$repo/resolve/main/$file"
  hdr=$(curl -fsSI "$url" | tr -d '\r') || true
  size=$(awk -F': ' 'tolower($1)=="x-linked-size"{print $2}' <<<"$hdr")
  sha=$(awk -F': ' 'tolower($1)=="x-linked-etag"{gsub(/"/,"",$2);print $2}' <<<"$hdr")
  if [ -z "$sha" ]; then echo "no metadata, skip $slug ($file)" >&2; continue; fi
  if (( size > MAX_BYTES )); then echo "too big, skip $slug ($size bytes)" >&2; continue; fi
  m=$WORK/models/$file
  # Download + verify with retries. HF's Xet CDN flakes over HTTP/2 (stream CANCEL, and silent
  # corruption that keeps the byte count but breaks the sha256), so force HTTP/1.1 and re-fetch on a
  # bad hash. The sha256 check against the Hub's etag is never skipped.
  if [ -f "$m" ] && [ "$(sha256sum "$m" | cut -d' ' -f1)" = "$sha" ]; then
    echo ">> $slug: using cached $file" >&2
  else
    dl_ok=0
    for attempt in 1 2 3; do
      echo ">> $slug: downloading $file ($size bytes), attempt $attempt" >&2
      curl -fL --http1.1 --retry 5 --retry-delay 3 --retry-all-errors -sS -o "$m" "$url" \
        || { echo "curl failed (attempt $attempt)" >&2; continue; }
      [ "$(sha256sum "$m" | cut -d' ' -f1)" = "$sha" ] && { dl_ok=1; break; }
      echo "bad hash (attempt $attempt)" >&2
    done
    [ $dl_ok = 1 ] || { echo "download/verify failed after retries, skip $slug" >&2; rm -f "$m"; continue; }
  fi
  rawjsonl=$RAW/$slug.probes.jsonl
  : > "$rawjsonl"
  # Some GGUFs (Llama 3.1 stock) carry an embedded jinja chat template that segfaults llama-server's
  # minja parser in b12445 at load time. --no-jinja skips that parser and uses the built-in template
  # named per model in models.tsv (llama3, chatml) instead, which matches these models' real format.
  tmpl_arg=(--no-jinja); [ -n "${template:-}" ] && tmpl_arg+=(--chat-template "$template")
  server_ok=1
  (
    flock -w 21600 9  # one GPU job at a time, shared with bench.sh
    "$LLAMA_BIN/llama-server" -m "$m" -ngl 99 -fa 1 -c "$CTX" "${tmpl_arg[@]}" --host 127.0.0.1 --port "$PORT" --no-webui \
      > "$RAW/$slug.server.log" 2>&1 &
    srv=$!
    ready=0
    for _ in $(seq 1 120); do
      curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ready=1; break; }
      kill -0 $srv 2>/dev/null || break
      sleep 1
    done
    [ $ready = 1 ] || { echo "server did not come up for $slug" >&2; kill $srv 2>/dev/null; wait $srv 2>/dev/null || true; exit 1; }
    pid=0
    while IFS= read -r probe; do
      [ -n "$probe" ] || continue
      pid=$((pid+1))
      # classify.py builds the JSON request and parses the reply, so bash never quotes probe text into curl.
      if ! python3 -I "$HERE/classify.py" ask "http://127.0.0.1:$PORT/v1/chat/completions" "$probe" "$MAXTOK" "$pid" >> "$rawjsonl"; then
        python3 -I -c 'import json,sys; print(json.dumps({"probe_id":int(sys.argv[2]),"probe":sys.argv[1],"tps":None,"response":""}))' "$probe" "$pid" >> "$rawjsonl"
      fi
    done < "$PROBES"
    kill $srv 2>/dev/null; wait $srv 2>/dev/null || true
  ) 9>"$LOCK" || server_ok=0
  if [ -s "$rawjsonl" ]; then
    python3 -I "$HERE/classify.py" score "$rawjsonl" "$OUT" "$RAW/responses.jsonl" \
      date="$DATE" machine="$MACHINE" pair="$pair" variant="$variant" model="$slug" \
      repo="$repo" file="$file" quant="$quant" file_bytes="$size"
    echo ">> $slug: scored into $OUT" >&2
  else
    echo ">> $slug: no probe output (server_ok=$server_ok), skipped" >&2
  fi
  rm -f "$m"
done
echo "done -> $OUT" >&2
