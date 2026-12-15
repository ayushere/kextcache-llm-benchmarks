# Image models on an 8 GB GPU (stable-diffusion.cpp, Vulkan)

Measured seconds per image, VRAM, GTT and RAM for three current open text-to-image models at 1024×1024 on the same RX 5700 XT 8 GB as the rest of this dataset. Part of the data behind https://kextcache.com/local-llm-benchmarks/.

Every number comes from a real run on 15 Dec 2026. The verbose stable-diffusion.cpp log of every run, the per-second sensor log and the exact commands are in `raw/2026-12-15-rx5700xt/`, so any row of `image-bench.csv` can be checked against the run that produced it.

Prompts were safe for work only: a mountain lake at sunrise, a still life of lemons and a carafe, and a lighthouse on a rocky coast. No other prompt was run. The images were looked at to confirm they were coherent pictures, then kept here as small JPEGs (`raw/.../img/`); output quality was not scored.

## Results

| Config | Runs | Wall s per image, mean (min-max) | Prompt encode s | Sampling s (s/step) | Decode s | Peak VRAM MiB | Peak GTT MiB | Peak sd-cli RSS MiB | Junction max C |
|---|---|---|---|---|---|---|---|---|---|
| klein4b-bf16-offload-vaetile | 3 | 62.3 (59.5-63.7) | 17.1 | 36.3 (9.08) | 7.7 | 7,502 | 898 | 7,764 | 84 |
| klein4b-bf16-offload | 3 | 85.1 (79.2-93.6) | 19.3 | 38.7 (9.68) | 25.9 | 7,574 | 1,908 | 8,092 | 84 |
| klein4b-bf16-nooffload | 1 | 76.0 (76.0-76.0) | 14.8 | 36.7 (9.18) | 23.5 | 7,502 | 1,908 | 5,113 | 82 |
| zimage | 2 | 550.2 (522.6-577.7) | 20.1 | 503.7 (18.00) | 24.5 | 7,626 | 1,561 | 7,753 | 95 |
| kromoss | 3 | 100.3 (96.4-105.0) | 3.8 | 92.7 (11.58) | 2.3 | 7,637 | 692 | 7,285 | 90 |

Crashed tries (segfaults in the first 30 s, retried; logs kept as *.tryN.fail.log): 9 of 21 tries in the runs above.

- **Wall s per image** is the time of one `sd-cli` process making one image: reading the weights (from disk or the page cache), encoding the prompt, sampling and decoding. The VM has 16 GB of RAM and cannot cache every file, so part of it is disk reads. The stage times come from the stable-diffusion.cpp log.
- **Peak VRAM** and **GTT** are read from amdgpu sysfs every second for the whole system (idle VRAM 11 MiB). GTT is system memory mapped for the GPU; the offload mode stages weights through it.
- **Peak sd-cli RSS** is the process's resident-memory high-water mark (`VmHWM`).

## What was run

| Config | Model and files (official repos, pinned commit) | Precision as run | Settings |
|---|---|---|---|
| `klein4b-bf16-offload` | [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) @ `e7b7dc27`: `flux-2-klein-4b.safetensors`, `text_encoder/` (Qwen3 4B), `vae/` | bf16 as published | 4 steps, CFG 1 (card), `--offload-to-cpu` |
| `klein4b-bf16-offload-vaetile` | same | bf16 | as above plus `--vae-tiling` |
| `klein4b-bf16-nooffload` | same | bf16 | no `--offload-to-cpu`; sd.cpp's auto-fit still kept the weights in RAM (one run, to check fit) |
| `kromoss` (`kromoss-q8-lora8fwd-teq4k-offload`) | [lodestones/Kromoss](https://huggingface.co/lodestones/Kromoss) @ `6aa0ae35`: `diffusion_models/kromoss_bf16_OPD-priming.safetensors`, `experimental/opd-priming-8-steps-dmd-lora_cfg-static_46000.safetensors`, `text_encoder/` (Qwen3.5 9B), `vae/flux2-vae_small.safetensors`, `tokenizer/tokenizer.json` | image model converted bf16 → q8_0 at load; text encoder q4_K (see below); LoRA applied unmerged (`--lora-apply-mode forward`) | the card's recommended pairing: 8 steps, CFG 1, euler, simple, shift 5, LoRA strength 1, `--offload-to-cpu` |
| `zimage` (`zimage-q8-28step-offload`) | [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) @ `04cc4abb`: `transformer/`, `text_encoder/` (Qwen3 4B), `vae/` | image model and text encoder converted bf16 → q8_0 at load | 28 steps (the card's minimum), CFG 4, `--offload-to-cpu` |

Every file was downloaded from the model author's own Hugging Face repo at the pinned commit and checked against the Hub's sha256 (LFS files) or git blob hash (small files) before use (`hfget.py`, log in `raw/.../hashes.txt`). Licences: all three repos are tagged Apache 2.0. The model files were deleted after the runs.

### Changes needed to load two of the models

stable-diffusion.cpp master-1247-bb5af6a could not load two of the official file sets as published, so they were repacked locally with `strepack.py`. It changes no tensor value: it renames tensors and writes them back to back into one file.

- **Z-Image transformer.** The diffusers layout keeps `to_q`, `to_k` and `to_v` as separate matrices; this build refused them (`invalid tensor part ... qkv.weight.1`, residency.cpp:917). `strepack.py zimage` applies sd.cpp's own diffusers-to-original name map (name_conversion.cpp) and writes q, k and v back to back as one `qkv` matrix (row-major concatenation along the first axis, the layout ComfyUI files use). 521 tensors in 2 shards became 453 tensors in one file, same byte total.
- **Kromoss text encoder.** sd.cpp crashed (segfault) while setting up the Qwen3.5 vision tower from these weights. Text-to-image does not use the vision tower (sd.cpp's MOSS-Image docs use a text-only GGUF), so `strepack.py prefix-model` then `drop-visual` added the `model.` prefix of the full checkpoint layout and left out the 333 `visual.*` tensors. The 426 language-model tensors are unchanged. That file was then converted once to q4_K with `sd-cli -M convert` (the docs use a Q4_K_M GGUF), because converting at load took 266 s per run.

Hashes of the repacked and converted files are in `raw/.../repack.log`.

- **Kromoss int8 file.** The card also offers `kromoss_int8_convrot_OPD-priming.safetensors` (5.4 GB). It loaded, but with the recommended LoRA this build either merged the LoRA into the int8 weights on the CPU (sd.cpp's default `merge` mode; the Kromoss card says to apply this LoRA unmerged, so that run was stopped by hand) or, with `--lora-apply-mode forward`, crashed as sampling started (general protection fault in `libggml-vulkan.so`, twice). With `--linear-type i8` and no LoRA, one 512×512 step took 281 s. Those attempts are in `run.log`, `raw/*.fail.log`, `raw/*.stopped-merge.log` and `probes/`; none is in the results. The timed Kromoss runs use the official bf16 file instead.

## Hardware and software

| | |
|---|---|
| GPU | AMD Radeon RX 5700 XT 8 GB (8,176 MiB), passed through to a Debian 13 VM on Proxmox |
| Tuning | custom undervolt: sclk max 2000 MHz at 1100 mV, power cap 195 W |
| VM | 6 vCPUs of an Intel Core i5-9400F, 16 GB RAM, no swap, kernel 7.3.4, Mesa RADV 26.1.6 |
| stable-diffusion.cpp | release master-1247-bb5af6a, official Ubuntu 24.04 Vulkan build (zip sha256 in `raw/.../meta.txt`) |

A lock file kept other GPU jobs off the card, runs were 15 s apart, and a watchdog would have stopped a run at 95 °C memory or 105 °C junction temperature (the maximum reached is in the table).

## Crashes

This VM produces random segfaults in several programs (llama.cpp and gcc as well as sd-cli), spread across CPUs. The runner retries a run that crashes within 30 s of starting, up to 3 times; crashed tries are counted in `image-bench.csv` (`crashed_tries`) and their logs are kept as `*.tryN.fail.log`. No completed run was discarded. The first klein run in `run.log` (04:18 to 04:20 UTC) was a smoke test; its files were renamed `smoke-klein4b-bf16-offload-r1` and it is not in the results.

## Files

| Path | What |
|---|---|
| `image-bench.csv` | One row per completed run: config, model, repo, commit, files, precision, steps, CFG, seed, wall and stage times, peaks, temperatures, tries, the sd-cli arguments |
| `summary.md` | The table above |
| `raw/2026-12-15-rx5700xt/` | `run.log`, `peaks.txt`, `sensors.csv` (1 s: temperatures, power, VRAM, GTT, free RAM, sd-cli RSS), `meta.txt`, `hashes.txt`, `repack.log`, one verbose sd-cli log per run, `probes/` (load tests that found the problems above), `img/` (512 px JPEGs of the outputs) |
| `scripts/` | `kc-img.sh` (runner), `kc-img-queue*.sh` (what was run, in order), `hfget.py`, `strepack.py`, `kcimgsum.py` (builds the CSV and summary) |

## Limits

- One GPU, one VM, one undervolt. A stock card, NVIDIA or Apple silicon will differ.
- 16 GB of RAM is tight for these models with offload; more RAM means fewer disk reads and shorter wall times.
- 1024×1024 only. Speed, not quality: no quality metric was computed and no adult or unsafe prompt was tested.
- Z-Image ran 2 images (28 steps each), the others 3.

## Redactions

The home folder in paths is written as `~` and the VM hostname is removed. No timing or memory number was changed.

Data CC BY 4.0, scripts MIT (see the repository root). Cite as: Kextcache.com, "Local LLM benchmarks", https://kextcache.com/local-llm-benchmarks/
