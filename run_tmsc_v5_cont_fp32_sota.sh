#!/bin/bash
set -e

# ==============================================================================
# TMSC v5 + FP32 Late-Stage Continuation SOTA Snapshot — 2026-12-12 23:03 CST
# Branch: sota_20261212 (requires ds_zero2.json + Phase-1 stage_8 from run_tmsc_v5_sota.sh)
#
# Verified 3-Dataset SOTA Results (Qwen2.5-3B-Instruct -> iGSM):
#   Teacher SFT (1e-6_6250):   iGSM=0.9960 | MMLU-Pro=0.3010 | Countdown=0.0030 | mean=0.4333
#   Baseline fixed alpha=0.2 (20261205_2358):
#     stage_5 (best balanced): iGSM=0.9040 | MMLU-Pro=0.4150 | Countdown=0.2470 | mean=0.5220
#     stage_8:                 iGSM=0.9500 | MMLU-Pro=0.4150 | Countdown=0.1630 | mean=0.5093
#     stage_9:                 iGSM=0.9520 | MMLU-Pro=0.3990 | Countdown=0.0670 | mean=0.4727
#
#   Phase 1 — TMSC v5 (bf16, run_tmsc_v5_sota.sh, 20261212_0240):
#     stage_8 (best balanced): iGSM=0.9360 | MMLU-Pro=0.4270 | Countdown=0.3580 | Gen-7=0.5844 (98.8% Base)
#
#   Phase 2 — TMSC v5 FP32 Continuation (this script, ds_zero2.json, 20261212_1511):
#     stage_9  (a=0.3847):     iGSM=0.9500 | MMLU-Pro=0.4120 | Countdown=0.3360 | Gen-7=0.5796 (98.0% Base)
#     stage_10 (a=0.4234):     iGSM=0.9720 | MMLU-Pro=0.4110 | Countdown=0.2810 | mean3=0.5547
#     stage_11 (fp32):         iGSM=0.9840 | MMLU-Pro=0.4010 | Countdown=0.2860 | Gen-7=0.5654 (HumanEval=0.7622) <-- Domain SOTA
# ==============================================================================

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=6

STUDENT_BASE="/mnt/local2/wxy/models/Qwen2.5-3B-Instruct"
TEACHER_SFT="/mnt/local2/wxy/models/Qwen2.5-3B-Instruct_iGSM_train_16_2w_1e-6_6250"
DOMAIN_DATA="/mnt/local2/wxy/LlamaFactory/data/iGSM_train_16_2w.json"
GENERAL_PROBE="/mnt/local2/wxy/anchored_learning/trl-main-0330/evaluation/datasets/countdown/countdown.jsonl"
PREV_RUN="${PREV_RUN:-/mnt/local2/wxy/anchored_recovery/outputs/qwen25_3b_igsm_bf16_tmsc_v5+anchored+T10xK4+tmsc_sa128+geometric+smin0.35+sareg0.5+20261212_0240}"

accelerate launch \
    --num_processes 2 \
    --main_process_port 29509 \
    --use_deepspeed \
    --deepspeed_config_file ds_zero2.json \
    train.py \
    --mode anchored \
    --resume_from_dir "${PREV_RUN}" \
    --resume_stage 8 \
    --stage_alpha_mode tmsc \
    --tmsc_pacing_mode geometric \
    --tmsc_alpha_max 0.80 \
    --stage_lr_scale_min 1.0 \
    --stage_step_scale_min 0.50 \
    --self_anchor_samples 128 \
    --self_anchor_reg_weight 1.0 \
    --self_anchor_reg_samples 256 \
    --self_anchor_reg_batch_size 2 \
    --exp_name qwen25_3b_igsm_fp32_tmsc_v5_cont \
    --student_model_path "${STUDENT_BASE}" \
    --teacher_model_path "${TEACHER_SFT}" \
    --data_path "${DOMAIN_DATA}" \
    --general_probe_path "${GENERAL_PROBE}" \
    --num_stages 14 \
    --epochs_per_stage 4 \
    --token_alpha_mode fixed \
    --interp_space logit \
    --beta 0.0 \
    --attn_lr_ratio 1.0 \
    --learning_rate 3e-6 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 6 \
    --logit_chunk_size 512 \
    --student_dtype float32 \
    --torch_dtype bfloat16 \
    --ref_dtype bfloat16 \
    --save_dtype bfloat16 \
    --save_every_stage
