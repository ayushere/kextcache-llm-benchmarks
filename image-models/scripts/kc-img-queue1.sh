#!/usr/bin/env bash
# Queue 1 (15 Dec 2026): FLUX.2 klein 4B full runs, then one smoke image each for Z-Image and Kromoss. Written by Claude Code.
R=$HOME/sdcpp/kc-img.sh D=$HOME/kc-dl-img
K=$D/klein; Z=$D/zimage; M=$D/kromoss
KA=(--diffusion-model $K/flux-2-klein-4b.safetensors --vae $K/vae/diffusion_pytorch_model.safetensors --llm $K/text_encoder/model.safetensors.index.json --cfg-scale 1.0 --steps 4)
$R klein4b-bf16-offload 3 "${KA[@]}" --offload-to-cpu
$R klein4b-bf16-offload-vaetile 3 "${KA[@]}" --offload-to-cpu --vae-tiling
$R klein4b-bf16-nooffload 1 "${KA[@]}"
while pgrep -f hfget.py > /dev/null; do sleep 30; done   # wait for the verified downloads
# Z-Image base: card settings 28-50 steps, CFG 3-5. bf16 DiT 12.3 GB + TE 8 GB exceed 16 GB RAM, so sd.cpp converts both to q8_0 at load.
$R zimage-q8-offload-smoke 1 --diffusion-model $Z/transformer/diffusion_pytorch_model.safetensors.index.json --vae $Z/vae/diffusion_pytorch_model.safetensors \
  --llm $Z/text_encoder/model.safetensors.index.json --tensor-type-rules '^text_encoders\.=q8_0,^model\.diffusion_model\.=q8_0' --cfg-scale 4.0 --steps 28 --offload-to-cpu
# Kromoss v3 int8 (official W8A8 file) + the card's recommended 8-step DMD LoRA: CFG 1, euler/simple, shift 5. TE 16.8 GB bf16 -> q4_K at load (sd.cpp's MOSS docs use a Q4_K_M Qwen3.5 9B).
PSUFFIX=' <lora:opd-priming-8-steps-dmd-lora_cfg-static_46000:1>' $R kromoss-int8-lora8-offload-smoke 1 --diffusion-model $M/diffusion_models/kromoss_int8_convrot_OPD-priming.safetensors \
  --vae $M/vae/flux2-vae_small.safetensors --llm $M/text_encoder/model.safetensors.index.json --tokenizer $M/tokenizer/tokenizer.json --lora-model-dir $M/experimental \
  --tensor-type-rules '^text_encoders\.=q4_K' --cfg-scale 1.0 --steps 8 --sampling-method euler --scheduler simple --flow-shift 5 --offload-to-cpu
echo QUEUE1_DONE >> $HOME/bench/img-2026-12-15/run.log
