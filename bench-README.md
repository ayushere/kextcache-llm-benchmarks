# Local LLM bench

`bench.sh` measures open models with `llama-bench` and appends one CSV row per model and context depth. It downloads one GGUF at a time from Hugging Face, checks its sha256 against the Hub's `x-linked-etag`, runs it fully offloaded (`-ngl 99`), then deletes it. Weights over 7 GiB are skipped because they leave no room for the KV cache on an 8 GB card.

It runs on Linux only: it needs `flock`, `sha256sum` and `/proc/meminfo`, and stops at once without them. Without an amdgpu card the VRAM and GTT columns stay blank. The M1 needs its own runner.

```bash
LLAMA_BIN=~/llama.cpp/b12445/llama-b12445 MACHINE="RX 5700 XT 8 GB (VM)" \
TUNING="custom undervolt: sclk max 2000 MHz at 1100 mV, power cap 195 W" \
./bench.sh models.tsv rx5700xt.csv
```

Each depth runs `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -d <depth> -r 3`: a 512-token prompt and 128 generated tokens, after 0 or 4,096 tokens already in the context. Every run holds `/tmp/kc-gpu.lock` so no other job shares the GPU.

| Column | Meaning |
|---|---|
| `pp_tps`, `pp_sd` | Prompt processing, tokens per second, mean and standard deviation over the reps |
| `tg_tps`, `tg_sd` | Generation, tokens per second |
| `ttft_ms` | Time to read the 512-token prompt at that depth, derived as 512 / `pp_tps`. It excludes model load |
| `vram_peak_mib`, `gtt_peak_mib` | Peak `mem_info_vram_used` and `mem_info_gtt_used` from amdgpu sysfs, sampled every 200 ms during the run. `*_idle_mib` is the reading just before it |
| `swap_peak_mib` | Peak swap in use during the run |
| `status` | `ok`, `failed` (llama-bench exited non-zero: see the log), `skipped_too_big`, `bad_hash`, `no_metadata`, `download_failed` |
| `cmd` | The exact llama-bench line |

Raw llama-bench JSON and stderr for every run are in `raw/<date>-<machine>/`. The combined data is `data/bench.csv` (and `data/bench-uncensored.csv`).
