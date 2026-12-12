#!/bin/bash
set -e

# ==============================================================================
# TMSC v5 SOTA Snapshot — 2026-12-12 14:50 CST
# Commit base: d2d70c3 (branch: loss_dynamic_alpha_v4)
#
# Verified 3-Dataset SOTA Results (Qwen2.5-3B-Instruct -> iGSM):
#   Baseline fixed alpha=0.2 (20261205_2358):
#     stage_5 (best balanced): iGSM=0.9040 | MMLU-Pro=0.4150 | Countdown=0.2470 | mean=0.5220
#     stage_8:                 iGSM=0.9500 | MMLU-Pro=0.4150 | Countdown=0.1630 | mean=0.5093
#     stage_9:                 iGSM=0.9520 | MMLU-Pro=0.3990 | Countdown=0.0670 | mean=0.4727
#   Teacher SFT (1e-6_6250):   iGSM=0.9960 | MMLU-Pro=0.3010 | Countdown=0.0030 | mean=0.4333
#
#   TMSC v5 (20261212_0240) — Phase 1 SOTA (balanced):
#     stage_3: iGSM=0.7440 | MMLU-Pro=0.4100 | Countdown=0.3600 | mean=0.5047
#     stage_4: iGSM=0.8640 | MMLU-Pro=0.4230 | Countdown=0.3240 | mean=0.5370
#     stage_5: iGSM=0.8800 | MMLU-Pro=0.4100 | Countdown=0.3780 | mean=0.5560
#     stage_6: iGSM=0.9100 | MMLU-Pro=0.3960 | Countdown=0.3660 | mean=0.5573
#     stage_7: iGSM=0.9220 | MMLU-Pro=0.4060 | Countdown=0.3540 | mean=0.5607
#     stage_8: iGSM=0.9360 | MMLU-Pro=0.4270 | Countdown=0.3580 | mean=0.5737  <-- Phase 1 SOTA
#   Phase 2 FP32 Continuation (see run_tmsc_v5_cont_fp32_sota.sh + ds_zero2.json):
#     stage_9:  iGSM=0.9500 | MMLU-Pro=0.4120 | Countdown=0.3360 | mean=0.5660
#     stage_10: iGSM=0.9720 | MMLU-Pro=0.4110 | Countdown=0.2810 | mean=0.5547  <-- Domain SOTA
# ==============================================================================

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=6

STUDENT_BASE="/mnt/local2/wxy/models/Qwen2.5-3B-Instruct"
TEACHER_SFT="/mnt/local2/wxy/models/Qwen2.5-3B-Instruct_iGSM_train_16_2w_1e-6_6250"
DOMAIN_DATA="/mnt/local2/wxy/LlamaFactory/data/iGSM_train_16_2w.json"
GENERAL_PROBE="/mnt/local2/wxy/anchored_learning/trl-main-0330/evaluation/datasets/countdown/countdown.jsonl"

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2 accelerate launch \
    --num_processes 3 \
    --mixed_precision bf16 \
    --main_process_port 29508 \
    train.py \
    --mode anchored \
    --stage_alpha_mode tmsc \
    --tmsc_pacing_mode geometric \
    --tmsc_alpha_max 0.35 \
    --stage_lr_scale_min 1.0 \
    --stage_step_scale_min 0.35 \
    --self_anchor_samples 128 \
    --self_anchor_reg_weight 0.5 \
    --self_anchor_reg_samples 256 \
    --self_anchor_reg_batch_size 2 \
    --exp_name qwen25_3b_igsm_bf16_tmsc_v5 \
    --student_model_path "${STUDENT_BASE}" \
    --teacher_model_path "${TEACHER_SFT}" \
    --data_path "${DOMAIN_DATA}" \
    --general_probe_path "${GENERAL_PROBE}" \
    --num_stages 10 \
    --epochs_per_stage 4 \
    --token_alpha_mode fixed \
    --interp_space logit \
    --beta 0.0 \
    --attn_lr_ratio 1.0 \
    --learning_rate 1e-5 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --logit_chunk_size 1024 \
    --use_8bit_adam \
    --student_dtype bfloat16 \
    --torch_dtype bfloat16 \
    --ref_dtype bfloat16 \
    --save_every_stage
