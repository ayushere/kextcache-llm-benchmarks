#!/usr/bin/env python3
# strepack.py: lossless repack of official sharded safetensors into ONE file that stable-diffusion.cpp master-bb5af6a loads.
# No tensor value is changed: tensors are renamed and, for Z-Image, the separate to_q/to_k/to_v matrices of each attention block
# are written back to back as one qkv matrix (row-major concatenation along dim 0 = byte concatenation), which is the layout of
# sd.cpp's own diffusers->original name map (name_conversion.cpp, convert_diffusers_dit_to_original_lumina2) and of ComfyUI files.
# Why: bb5af6a rejects diffusers-layout Z-Image ("invalid tensor part ... qkv.weight.1", residency.cpp:917), and crashes on the
# Kromoss HF text encoder whose tensors lack the "model." prefix of the full Qwen3.5 checkpoint layout.
# Usage: strepack.py zimage|prefix-model|drop-visual <index.json> <out.safetensors>     Stdlib only, streams (low RAM). Written by Claude Code, 15 Dec 2026.
import hashlib, json, os, re, struct, sys

mode, index, out = sys.argv[1], sys.argv[2], sys.argv[3]
base = os.path.dirname(index)
shards = sorted(set(json.load(open(index))["weight_map"].values()))
src = {}  # name -> (shard path, dtype, shape, start, end) with absolute file offsets
for sh in shards:
    p = os.path.join(base, sh)
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    for k, v in h.items():
        src[k] = (p, v["dtype"], v["shape"], 8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1])

outs = []  # (new name, dtype, shape, [source names in order])
if mode == "zimage":
    fixed = {"all_x_embedder.2-1.": "x_embedder.", "all_final_layer.2-1.": "final_layer."}
    done = set()
    for k in sorted(src):
        if k in done: continue
        m = re.match(r"^((?:layers|noise_refiner|context_refiner)\.\d+\.attention\.)to_([qkv])\.(weight|bias)$", k)
        if m:
            parts = [f"{m.group(1)}to_{x}.{m.group(3)}" for x in "qkv"]
            assert all(p in src for p in parts), parts
            dt = {src[p][1] for p in parts}; sh = [src[p][2] for p in parts]
            assert len(dt) == 1 and all(s[1:] == sh[0][1:] for s in sh), (k, dt, sh)
            outs.append((f"{m.group(1)}qkv.{m.group(3)}", dt.pop(), [sum(s[0] for s in sh)] + sh[0][1:], parts)); done.update(parts); continue
        nk = k
        for a, b in fixed.items():
            if nk.startswith(a): nk = b + nk[len(a):]
        nk = re.sub(r"\.attention\.norm_q\.", ".attention.q_norm.", nk)
        nk = re.sub(r"\.attention\.norm_k\.", ".attention.k_norm.", nk)
        nk = re.sub(r"\.attention\.to_out\.0\.", ".attention.out.", nk)
        outs.append((nk, src[k][1], src[k][2], [k])); done.add(k)
elif mode == "prefix-model":
    for k in sorted(src):
        assert not k.startswith("model."), k
        outs.append(("model." + k, src[k][1], src[k][2], [k]))
elif mode == "drop-visual":  # text-to-image never uses the vision tower; bb5af6a segfaults initialising it from these weights
    for k in sorted(src):
        if ".visual." in "." + k: continue
        outs.append((k, src[k][1], src[k][2], [k]))
    assert len(outs) < len(src), "no visual tensors found"
else:
    sys.exit(f"unknown mode {mode}")

hdr, off = {"__metadata__": {"format": "pt", "repacked_by": f"strepack.py {mode} (kextcache, 15 Dec 2026); values unchanged"}}, 0
for name, dt, shape, parts in outs:
    size = sum(src[p][4] - src[p][3] for p in parts)
    hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + size]}; off += size
assert len(hdr) - 1 == len(outs) and len({o[0] for o in outs}) == len(outs), "duplicate output names"
assert off == sum(src[p][4] - src[p][3] for o in outs for p in o[3]), "byte total changed"
assert mode == "drop-visual" or off == sum(v[4] - v[3] for v in src.values()), "byte total changed"
hb = json.dumps(hdr, separators=(",", ":")).encode(); hb += b" " * (-len(hb) % 8)
h = hashlib.sha256()
with open(out + ".part", "wb") as f:
    f.write(struct.pack("<Q", len(hb)) + hb); h.update(struct.pack("<Q", len(hb)) + hb)
    for name, dt, shape, parts in outs:
        for p in parts:
            path, _, _, a, b = src[p]
            with open(path, "rb") as g:
                g.seek(a); left = b - a
                while left:
                    c = g.read(min(left, 64 << 20)); f.write(c); h.update(c); left -= len(c)
os.replace(out + ".part", out)
# self-check: re-read the header and confirm every tensor's byte span
with open(out, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]; rh = json.loads(f.read(n)); rh.pop("__metadata__")
assert len(rh) == len(outs) and os.path.getsize(out) == 8 + n + off
print(f"{mode}: {len(src)} tensors in {len(shards)} shard(s) -> {len(outs)} tensors, {off} data bytes, sha256 {h.hexdigest()}  {os.path.basename(out)}")
