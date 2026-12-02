# anchored_recovery
CUDA_VISIBLE_DEVICES=6,7 accelerate launch \
    --num_processes 2 \
    --mixed_precision bf16 \
    --main_process_port 29505 \
    train.py \
    --mode anchored \
    --exp_name qwen25_3b_igsm \
    --student_model_path "${STUDENT_BASE}" \
    --teacher_model_path "${TEACHER_SFT}" \
    --data_path "${DOMAIN_DATA}" \
    --general_probe_path "${GENERAL_PROBE}" \
    --num_stages 5 \
    --epochs_per_stage 2 \
    --token_alpha_mode jsd_gate \
    --token_alpha_min 0.05 \
    --token_alpha_max 0.90 \
    --token_alpha_tau 0.15 \
    --attn_lr_ratio 0.2 \
    --learning_rate 1.5e-5 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --logit_chunk_size 512 \
    --use_8bit_adam \
    --save_every_stage

