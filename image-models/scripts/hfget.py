#!/usr/bin/env python3
# hfget.py: download files from one Hugging Face repo at a pinned commit and verify each one
# against the Hub's own hashes (sha256 for LFS files, git blob sha1 for small files).
# Usage: hfget.py <repo> <revision> <dest_dir> <hashlog> <path> [<path> ...]
# Written by Claude Code, 15 Dec 2026. Stdlib only.
import hashlib, json, os, sys, urllib.request

repo, rev, dest, hashlog, paths = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]

def api(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)

# Hub metadata for every requested path, at the pinned revision
meta = {}
for d in sorted({os.path.dirname(p) for p in paths}):
    for e in api(f"https://huggingface.co/api/models/{repo}/tree/{rev}/{d}"):
        meta[e["path"]] = e

ok = True
for p in paths:
    e = meta.get(p)
    if not e:
        print(f"MISSING on Hub: {repo}@{rev}:{p}"); ok = False; continue
    out = os.path.join(dest, p); os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    lfs = e.get("lfs")
    if lfs:
        want, h = lfs["oid"], hashlib.sha256()
    else:
        want, h = e["oid"], hashlib.sha1(); h.update(b"blob %d\0" % e["size"])
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{p}"
    for attempt in range(3):
        try:
            h2 = h.copy()
            with urllib.request.urlopen(url, timeout=120) as r, open(out + ".part", "wb") as f:
                while chunk := r.read(8 << 20):
                    h2.update(chunk); f.write(chunk)
            break
        except Exception as ex:
            print(f"retry {attempt+1} {p}: {ex}")
    else:
        ok = False; continue
    got = h2.hexdigest()
    if got != want:
        print(f"BAD HASH {p}: got {got} want {want}"); os.remove(out + ".part"); ok = False; continue
    os.replace(out + ".part", out)
    kind = "sha256" if lfs else "gitsha1"
    with open(hashlog, "a") as f:
        f.write(f"{repo}@{rev} {p} {e['size']} {kind}:{got} verified\n")
    print(f"ok {p} ({e['size']/1e9:.2f} GB) {kind} verified")
sys.exit(0 if ok else 1)
