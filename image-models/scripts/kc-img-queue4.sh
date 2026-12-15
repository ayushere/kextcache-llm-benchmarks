#!/usr/bin/env bash
# Queue 4 (15 Dec 2026): Kromoss from the official bf16 OPD-priming file (converted to q8_0 at load) with the card's 8-step LoRA
# applied unmerged (the int8 file + forward LoRA crashed in libggml-vulkan; merge mode is against the card's advice), then Z-Image.
# Written by Claude Code.
set -u
R=$HOME/sdcpp/kc-img.sh D=$HOME/kc-dl-img OUT=$HOME/bench/img-2026-12-15
Z=$D/zimage; M=$D/kromoss
while pgrep -f "[h]fget.py" > /dev/null; do sleep 15; done
grep -q "ok diffusion_models/kromoss_bf16_OPD-priming" $OUT/dl-kromoss-bf16.log || { echo "bf16 download failed" >> $OUT/run.log; exit 1; }
PSUFFIX=' <lora:opd-priming-8-steps-dmd-lora_cfg-static_46000:1>' $R kromoss-q8-lora8fwd-teq4k-offload 3 \
  --diffusion-model $M/diffusion_models/kromoss_bf16_OPD-priming.safetensors --vae $M/vae/flux2-vae_small.safetensors \
  --llm $M/qwen3.5-9b-te-textonly-q4_K.gguf --tokenizer $M/tokenizer/tokenizer.json --lora-model-dir $M/experimental --lora-apply-mode forward \
  --tensor-type-rules '^model\.diffusion_model\.=q8_0' --cfg-scale 1.0 --steps 8 --sampling-method euler --scheduler simple --flow-shift 5 --offload-to-cpu
$R zimage-q8-28step-offload 2 --diffusion-model $Z/z-image-dit-repacked.safetensors --vae $Z/vae/diffusion_pytorch_model.safetensors \
  --llm $Z/text_encoder/model.safetensors.index.json --tensor-type-rules '^text_encoders\.=q8_0,^model\.diffusion_model\.=q8_0' \
  --cfg-scale 4.0 --steps 28 --offload-to-cpu
echo QUEUE4_DONE >> $OUT/run.log
