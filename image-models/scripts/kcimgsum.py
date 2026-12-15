#!/usr/bin/env python3
# kcimgsum.py: build image-bench.csv (one row per successful run) and a per-config summary from the raw bench folder.
# Usage: kcimgsum.py <bench_dir> <out_csv> <out_summary_md>. Reads peaks.txt, run.log, raw/<tag>-rN.log. Written by Claude Code, 15 Dec 2026.
import csv, re, statistics, sys
from pathlib import Path

D, OUT, SUM = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
CONF = {  # config prefix -> (model, repo, revision, files, precision as run)
 "klein4b-bf16-offload-vaetile": ("FLUX.2 klein 4B", "black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294",
   "flux-2-klein-4b.safetensors; text_encoder/ (Qwen3 4B, 2 shards); vae/", "all bf16 as published; --offload-to-cpu --vae-tiling"),
 "klein4b-bf16-offload": ("FLUX.2 klein 4B", "black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294",
   "flux-2-klein-4b.safetensors; text_encoder/ (Qwen3 4B, 2 shards); vae/", "all bf16 as published; --offload-to-cpu"),
 "klein4b-bf16-nooffload": ("FLUX.2 klein 4B", "black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294",
   "flux-2-klein-4b.safetensors; text_encoder/ (Qwen3 4B, 2 shards); vae/", "all bf16 as published; no --offload-to-cpu (sd.cpp auto-fit)"),
 "zimage": ("Z-Image (base)", "Tongyi-MAI/Z-Image", "04cc4abb7c5069926f75c9bfde9ef43d49423021",
   "transformer/ (2 shards); text_encoder/ (Qwen3 4B, 3 shards); vae/", "DiT and text encoder converted bf16 -> q8_0 at load; VAE as published"),
 "kromoss": ("Kromoss v3 (OPD-priming) + 8-step DMD LoRA (applied unmerged)", "lodestones/Kromoss", "6aa0ae3503a073dc1b23d506a188972cc3cb8972",
   "diffusion_models/kromoss_bf16_OPD-priming.safetensors; experimental/opd-priming-8-steps-dmd-lora_cfg-static_46000.safetensors; text_encoder/ (Qwen3.5 9B, 4 shards); vae/flux2-vae_small.safetensors; tokenizer/tokenizer.json",
   "image model converted bf16 -> q8_0 at load; text encoder (vision tower dropped) converted once to q4_K GGUF; LoRA --lora-apply-mode forward"),
}
def conf(tag):
    for k in sorted(CONF, key=len, reverse=True):
        if tag.startswith(k): return k
    return None

peaks = {}
for ln in open(D / "peaks.txt"):
    f = ln.split(); kv = dict(x.split("=", 1) for x in f[1:])
    peaks.setdefault(f[0], []).append(kv)
cmds = {m.group(1): m.group(2) for m in re.finditer(r"\] \[(\S+)\] try \d+ seed \d+ prompt \d+: (.*)", open(D / "run.log").read())}
num = lambda pat, s: (float(m.group(1)) if (m := re.search(pat, s)) else None)
rows = []
for tag, tries in peaks.items():
    if tag.startswith("smoke-") or not tries or tries[-1]["rc"] != "0": continue
    c = conf(tag); log = (D / "raw" / f"{tag}.log").read_text(errors="replace")
    if not c: continue
    model, repo, rev, files, prec = CONF[c]; p = tries[-1]
    steps = int(num(r"--steps (\d+)", cmds.get(tag, "")) or 0)
    sample = num(r"sample completed in ([\d.]+) s", log)
    rows.append({"date": "2026-12-15", "config": c, "run": tag.rsplit("-r", 1)[1].split("-")[0] if "-r" in tag else "", "model": model, "repo": repo, "revision": rev,
        "files": files, "precision_as_run": prec, "width": 1024, "height": 1024, "steps": steps,
        "cfg": num(r"--cfg-scale ([\d.]+)", cmds.get(tag, "")), "seed": int(tag.rsplit("-r", 1)[1]),
        "wall_s": float(p["wall_s"]), "encode_s": num(r"encode_prompt completed in ([\d.]+) s", log), "sample_s": sample,
        "s_per_step": round(sample / steps, 2) if sample and steps else None, "decode_s": num(r"vae_decode completed in ([\d.]+) s", log),
        "vram_peak_mib": int(p["vram_peak_mib"]), "vram_idle_mib": int(p["vram_idle_mib"]), "gtt_peak_mib": int(p["gtt_peak_mib"]),
        "gtt_idle_mib": int(p["gtt_idle_mib"]), "sd_rss_peak_mib": int(p["sd_rss_peak_mib"]), "memavail_min_mib": int(p["memavail_min_mib"]),
        "mem_temp_max_c": int(p["mem_temp_max"]), "junction_max_c": int(p["junction_max"]), "tries": len(tries),
        "crashed_tries": sum(t["rc"] != "0" for t in tries), "status": "ok", "args": cmds.get(tag, "").replace(str(Path.home()), "~")})
rows.sort(key=lambda r: (r["config"], int(r["seed"])))
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

out = ["| Config | Runs | Wall s per image, mean (min-max) | Prompt encode s | Sampling s (s/step) | Decode s | Peak VRAM MiB | Peak GTT MiB | Peak sd-cli RSS MiB | Junction max C |", "|---|---|---|---|---|---|---|---|---|---|"]
for c in CONF:
    rs = [r for r in rows if r["config"] == c]
    if not rs: continue
    m = lambda k: statistics.mean(r[k] for r in rs if r[k] is not None)
    out.append(f"| {c} | {len(rs)} | {m('wall_s'):.1f} ({min(r['wall_s'] for r in rs):.1f}-{max(r['wall_s'] for r in rs):.1f}) | {m('encode_s'):.1f} | {m('sample_s'):.1f} ({m('s_per_step'):.2f}) | {m('decode_s'):.1f} | {max(r['vram_peak_mib'] for r in rs):,} | {max(r['gtt_peak_mib'] for r in rs):,} | {max(r['sd_rss_peak_mib'] for r in rs):,} | {max(r['junction_max_c'] for r in rs)} |")
crash = sum(r["crashed_tries"] for r in rows); tries = sum(r["tries"] for r in rows)
out.append(f"\nCrashed tries (segfaults in the first 30 s, retried; logs kept as *.tryN.fail.log): {crash} of {tries} tries in the runs above.")
open(SUM, "w").write("\n".join(out) + "\n"); print("\n".join(out))
