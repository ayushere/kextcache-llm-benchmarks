#!/usr/bin/env bash
# Queue 2 (15 Dec 2026): refill klein vae-tiling run 2 (instant crashes x2), delete klein, then repack the Kromoss text encoder and
# the Z-Image transformer losslessly (strepack.py) so sd.cpp bb5af6a can load them. Written by Claude Code.
set -u
R=$HOME/sdcpp/kc-img.sh D=$HOME/kc-dl-img OUT=$HOME/bench/img-2026-12-15
K=$D/klein; Z=$D/zimage; M=$D/kromoss
START=2 $R klein4b-bf16-offload-vaetile 2 --diffusion-model $K/flux-2-klein-4b.safetensors --vae $K/vae/diffusion_pytorch_model.safetensors --llm $K/text_encoder/model.safetensors.index.json --cfg-scale 1.0 --steps 4 --offload-to-cpu --vae-tiling
grep -q "ok klein4b-bf16-offload-vaetile-r2" $OUT/run.log && rm -rf $K && echo "[$(date -u +%FT%TZ)] deleted klein model files" >> $OUT/run.log
python3 -I $HOME/sdcpp/strepack.py prefix-model $M/text_encoder/model.safetensors.index.json $M/qwen3.5-9b-te-repacked.safetensors >> $OUT/repack.log 2>&1 \
  && rm -f $M/text_encoder/model-0000*-of-00004.safetensors && echo "[$(date -u +%FT%TZ)] repacked Kromoss TE, removed its 4 shards" >> $OUT/run.log
python3 -I $HOME/sdcpp/strepack.py zimage $Z/transformer/diffusion_pytorch_model.safetensors.index.json $Z/z-image-dit-repacked.safetensors >> $OUT/repack.log 2>&1 \
  && rm -f $Z/transformer/diffusion_pytorch_model-0000*-of-00002.safetensors && echo "[$(date -u +%FT%TZ)] repacked Z-Image DiT, removed its 2 shards" >> $OUT/run.log
echo QUEUE2_DONE >> $OUT/run.log
