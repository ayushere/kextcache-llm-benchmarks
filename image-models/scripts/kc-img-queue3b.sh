#!/usr/bin/env bash
# Queue 3b (15 Dec 2026; queue 3 was stopped because sd.cpp merged the LoRA into the int8 weights, which the Kromoss card advises against): the timed Kromoss and Z-Image runs, after the lossless repacks (strepack.py) and the one-off q4_K
# conversion of Kromoss's text encoder (sd-cli -M convert). Written by Claude Code.
set -u
R=$HOME/sdcpp/kc-img.sh D=$HOME/kc-dl-img OUT=$HOME/bench/img-2026-12-15
Z=$D/zimage; M=$D/kromoss
# Kromoss v3 OPD-priming int8 (official file) + the card's recommended 8-step DMD LoRA: CFG 1, euler/simple, shift 5.
PSUFFIX=' <lora:opd-priming-8-steps-dmd-lora_cfg-static_46000:1>' $R kromoss-int8-lora8fwd-teq4k-offload 3 \
  --diffusion-model $M/diffusion_models/kromoss_int8_convrot_OPD-priming.safetensors --vae $M/vae/flux2-vae_small.safetensors \
  --llm $M/qwen3.5-9b-te-textonly-q4_K.gguf --tokenizer $M/tokenizer/tokenizer.json --lora-model-dir $M/experimental --lora-apply-mode forward \
  --cfg-scale 1.0 --steps 8 --sampling-method euler --scheduler simple --flow-shift 5 --offload-to-cpu
# Z-Image base at the card's minimum 28 steps, CFG 4; DiT (repacked) and text encoder converted bf16 -> q8_0 at load.
$R zimage-q8-28step-offload 2 --diffusion-model $Z/z-image-dit-repacked.safetensors --vae $Z/vae/diffusion_pytorch_model.safetensors \
  --llm $Z/text_encoder/model.safetensors.index.json --tensor-type-rules '^text_encoders\.=q8_0,^model\.diffusion_model\.=q8_0' \
  --cfg-scale 4.0 --steps 28 --offload-to-cpu
echo QUEUE3B_DONE >> $OUT/run.log
