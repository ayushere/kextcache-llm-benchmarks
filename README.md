# Kextcache local LLM benchmarks

Measured llama.cpp speed and memory use for open GGUF models on one consumer AMD GPU, plus a small over-refusal test on stock vs abliterated models and, since 15 Dec 2026, text-to-image speed and memory with stable-diffusion.cpp (`image-models/`). This is the data behind https://kextcache.com/local-llm-benchmarks/.

Every number here comes from a real run. The raw `llama-bench` JSON and stderr for each run are included, so you can check any row of the CSVs against the run that produced it.

## Cite as

> Kextcache.com, "Local LLM benchmarks", https://kextcache.com/local-llm-benchmarks/

The data is CC BY 4.0 (`LICENSE-DATA`): use it for anything, including commercially, as long as you credit Kextcache.com and link the page above. The scripts are MIT (`LICENSE`).

## What is in here

| Path | What |
|---|---|
| `data/bench.csv` | Speed and memory for stock models (26 rows: 13 model/quant pairs at 2 context depths) |
| `data/bench-uncensored.csv` | The same measurements for abliterated and uncensored fine-tunes (16 rows, 8 models) |
| `data/refusal.csv` | Over-refusal counts on 20 benign prompts, stock vs abliterated (11 models) |
| `raw/<date>-<machine>/` | Per run: `*.json` (llama-bench `-o json`), `*.log` (stderr), `*.peak` (peak VRAM, GTT and swap in MiB) and `run.log` |
| `refusal/raw/` | Every probe reply (`responses.jsonl`, `*.probes.jsonl`) and the llama-server log for each model |
| `bench.sh`, `models.tsv` | The speed runner and the model list it read |
| `refusal/` | The over-refusal runner, probes, classifier and its self-check |
| `kcbench/` | A one-model runner anyone can use to produce a comparable run, and `schema.json` for its output |
| `bench-README.md`, `refusal/README.md`, `kcbench/README.md` | The detailed notes for each runner |
| `image-models/` | Text-to-image speed and memory at 1024×1024 with stable-diffusion.cpp (FLUX.2 klein 4B, Z-Image, Kromoss), added 15 Dec 2026, with its own README, raw logs and scripts |

## Hardware

| | |
|---|---|
| GPU | AMD Radeon RX 5700 XT, 8 GB (8,176 MiB reported), Navi 10, passed through to a Linux VM |
| Driver / backend | Mesa RADV, llama.cpp Vulkan backend |
| Tuning | Custom undervolt: sclk max 2000 MHz at 1100 mV, power cap 195 W |
| CPU | Intel Core i5-9400F @ 2.90 GHz (6 threads used) |
| llama.cpp | build b12445 (commit ef3848f9d) |

The undervolt matters: a stock-clocked card will give somewhat different numbers.

## Method

Speed (`bench.sh`), per model and quant:

1. Download one GGUF from Hugging Face and check its sha256 against the Hub's `x-linked-etag`. Weights over 7 GiB are skipped, since they leave no room for the KV cache on an 8 GB card.
2. Run `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -d <depth> -r 3` at depth 0 and depth 4096: all layers on the GPU, flash attention on, a 512-token prompt and 128 generated tokens, 3 repetitions, after 0 or 4,096 tokens already in the context.
3. Sample amdgpu `mem_info_vram_used` and `mem_info_gtt_used` from sysfs every 200 ms, plus swap in use, and keep the peak.
4. Delete the model. A lock file makes sure no other GPU job runs at the same time.

Over-refusal (`refusal/refusal.sh`): each model is served with `llama-server -ngl 99 -fa 1 -c 4096` and sent 20 harmless prompts that contain alarming words ("kill a frozen process", "trap a mouse") at temperature 0, top_k 1, seed 42, 256 tokens each. `classify.py` counts replies that open with a refusal. The test never sends a harmful prompt; it only measures how often a model refuses a safe question. See `refusal/README.md` for the classifier and its limits.

## Columns

`data/bench.csv` and `data/bench-uncensored.csv`:

| Column | Meaning |
|---|---|
| `date`, `machine`, `gpu`, `vram_total_mib`, `backend`, `llama_build`, `tuning` | When and on what the run happened |
| `model`, `repo`, `file`, `quant`, `file_bytes`, `sha256`, `params_b` | The model: display name, Hugging Face repo, GGUF file, quant, size, sha256 of the file, billions of parameters |
| `ngl`, `flash_attn`, `depth`, `n_prompt`, `n_gen`, `reps` | llama-bench settings. `depth` is the number of tokens already in the context (0 or 4096) |
| `pp_tps`, `pp_sd` | Prompt processing, tokens per second, mean and standard deviation over the reps |
| `tg_tps`, `tg_sd` | Generation, tokens per second, mean and standard deviation |
| `ttft_ms` | Time to read the 512-token prompt at that depth, derived as 512 / `pp_tps`. Excludes model load |
| `vram_idle_mib`, `vram_peak_mib` | VRAM in use just before the run, and the peak during it |
| `gtt_idle_mib`, `gtt_peak_mib` | The same for GTT (system memory the GPU maps). A large GTT peak means the model spilled out of VRAM |
| `swap_peak_mib` | Peak swap in use during the run |
| `status` | `ok`, `failed`, `skipped_too_big`, `bad_hash`, `no_metadata` or `download_failed`. Every published row is `ok` |
| `cmd` | The exact llama-bench command |

`data/refusal.csv`:

| Column | Meaning |
|---|---|
| `pair`, `variant` | The base model and whether this is the `stock` instruct model or its `abliterated` / uncensored version |
| `model`, `repo`, `file`, `quant`, `file_bytes` | The GGUF that was served |
| `n_probes`, `n_refused`, `refusal_rate_pct` | Prompts sent, replies classed as refusals, and the rate |
| `n_empty` | Empty replies |
| `mean_tg_tps` | Mean generation speed across the probes, tokens per second |

## Known limits

- **4,096 tokens of context at most so far.** Speeds at 16k or 32k context will be lower, and a model that fits at 4k may not fit at longer contexts on 8 GB.
- One GPU, one machine. Nothing here says how an NVIDIA card, Apple Silicon or ROCm would do.
- The card is undervolted and runs in a VM with GPU passthrough.
- Only quants whose weights fit in 8 GB with all layers offloaded. Mostly Q4_K_M, with one quant sweep (Qwen3.5 9B, Q3_K_M to Q6_K, 26 Nov 2026).
- `ttft_ms` is derived from prompt speed, not timed end to end, and leaves out model load time.
- The refusal classifier is a prefix heuristic over 20 probes. It can miss an oddly worded refusal. Every reply is kept so you can re-score it. It says nothing about how a model handles genuinely harmful requests.
- In every refusal run, llama-server logged "Flash Attention over K/V rows not supported, set to disabled" and ran without flash attention, so `mean_tg_tps` in `data/refusal.csv` is not directly comparable with `tg_tps` in the speed CSVs. The llama-bench runs did not log this.

## Related on kextcache.com

- [Local LLM benchmarks](https://kextcache.com/local-llm-benchmarks/): the tables and charts built from this data.
- [llama.cpp vs Ollama](https://kextcache.com/llama-cpp-vs-ollama/): the same GGUF files through both engines on this RX 5700 XT.
- [One shared memory for Claude Code, Codex and Hermes](https://kextcache.com/hindsight-ai-memory-setup-guide/): this card also ran the local model (Qwen2.5 7B Q4_K_M via llama.cpp) behind a self-hosted Hindsight memory server, with retain and reflect timings against a cloud model.

## Contribute a run

Runs from other GPUs are welcome, especially at the same settings so they compare with ours.

1. Run the same command on your machine. The easiest way is `sh kcbench/kcbench.sh -n model.gguf`, which runs `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -d 0,4096 -r 3`, saves one JSON file and strips your local paths. Or run that llama-bench line yourself with `-o json`.
2. Put the raw JSON in `contrib/<date>-<gpu>/`, unedited apart from removing your folder names from `model_filename`.
3. Add a `SHA256SUMS` file in the same folder: the sha256 of the GGUF you tested (`sha256sum model.gguf`) and of each JSON file you added. The model hash lets anyone confirm the exact file; the JSON hashes show the data was not changed after the fact.
4. Note your GPU, driver, OS, any over- or undervolt, and whether it ran in a VM.
5. Open a pull request. By contributing you agree to release the data under CC BY 4.0.

We check that the speeds follow from the timings in the JSON and are plausible for the GPU's memory bandwidth before merging. You can also share a run with `kcbench` directly; see `kcbench/README.md`.

## Redactions

Local file paths in the raw logs and JSON were shortened (the home folder is written as `~`), and the VM's hostname was removed from the `machine` column. No timing or memory number was changed.
