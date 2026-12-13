# kcbench

kcbench runs llama.cpp's `llama-bench` on one GGUF model with fixed settings, saves the result as a JSON file, and asks whether you want to share it with kextcache.com. Shared runs wait for review before anyone sees them.

```bash
sh kcbench.sh model.gguf
```

It needs Linux or macOS, `curl`, and `llama-bench` from llama.cpp on your PATH (or `LLAMA_BENCH=/path/to/llama-bench`).

- `-y` shares the run without asking, `-n` never shares it.
- `sh kcbench.sh upload kcbench-<model>-<time>.json` shares a run you saved earlier.

## What it measures

```
llama-bench -m model.gguf -ngl 99 -fa 1 -p 512 -n 128 -d 0,4096 -r 3
```

Up to 99 layers go on the GPU, which is every layer of almost every model, and flash attention is on. Each test reads a 512-token prompt and generates 128 tokens, first with an empty context and then with 4,096 tokens already in it, three times each. Our own table at `/local-llm-benchmarks/` uses the same settings, so your numbers compare with ours. Pick a quant that fits in your GPU's memory. If it doesn't fit, llama-bench may fail, and kcbench saves nothing. Some drivers instead move part of the model to system memory, and the run comes out slower than the card can go.

## What it sends

Only the JSON file it saves, and you can read it before you answer. It holds your OS and CPU architecture, RAM and VRAM size, the CPU and GPU names llama-bench reports, the llama.cpp build and settings, the model's file name and sha256, and the timings. kcbench strips the model's folder, so your user name and paths stay on your machine. The format is in `schema.json`.

The upload server keeps a hash of your IP address to enforce the limit of 20 uploads an hour. After that hour, the hash is deleted the next time anyone uploads a run or a moderator opens the review queue, and when your run is reviewed. The address itself is never stored.

## After you upload

The server refuses a run if its speeds don't follow from its own timings the way llama-bench writes them, or if no hardware could reach them. That catches a hand-edited number, not a carefully faked file, so a run that passes still waits for review, with notes for the reviewer when a speed looks too fast for the GPU's memory bandwidth, when layers ran on the CPU, or when the repetitions varied by more than 10%. Approved runs are published under CC BY 4.0.

kcbench itself is MIT licensed.
