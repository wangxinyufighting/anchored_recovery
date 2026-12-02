#!/bin/bash
set -e

# ==============================================================================
# Lossless Anchored Learning for Post-Hoc Capability Recovery (2 x 48GB GPUs)
# ==============================================================================

export CUDA_VISIBLE_DEVICES=6,7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

STUDENT_BASE="/mnt/local2/wxy/models/Qwen2.5-3B-Instruct"
TEACHER_SFT="/mnt/local2/wxy/models/Qwen2.5-3B-Instruct_iGSM_train_16_2w_1e-6_6250"
DOMAIN_DATA="/mnt/local2/wxy/LlamaFactory/data/iGSM_train_16_2w.json"
GENERAL_PROBE="/path/to/your_general_benchmark.jsonl"   # 可选：不想跑通用域探针可去掉该参数

# 1) 主方法：分阶段锚定续延 (Anchored Learning, T=5 x K=2, alpha=0.5 -> eta=31/32)
accelerate launch \
    --num_processes 2 \
    --main_process_port 29505 \
    --use_deepspeed \
    --deepspeed_config_file ds_zero2.json \
    train.py \
    --mode anchored \
    --exp_name qwen25_3b_igsm \
    --student_model_path "${STUDENT_BASE}" \
    --teacher_model_path "${TEACHER_SFT}" \
    --data_path "${DOMAIN_DATA}" \
    --general_probe_path "${GENERAL_PROBE}" \
    --num_stages 5 \
    --epochs_per_stage 2 \
    --alpha 0.5 \
    --learning_rate 1e-5 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --logit_chunk_size 256 \
    --save_every_stage

# 2) 关键机理对照组 A：Static Target (同样 T=5 x K=2 重启优化器，但固定 ref=base, eta=31/32)
# 只需将上面命令中的 --mode anchored 改为 --mode static 即可

# 3) 关键机理对照组 B：Endpoint-Matched One-Shot (1 x 10 epochs, 固定 ref=base, eta=31/32)
# 只需将上面命令中的 --mode anchored 改为 --mode oneshot 即可
