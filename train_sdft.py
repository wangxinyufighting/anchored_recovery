"""
Exact On-Policy Self-Distillation Fine-Tuning (SDFT) Baseline.

Faithful implementation of:
  "Self-Distillation Enables Continual Learning" (Shenfeld, Damani, Hubotter, Agrawal, 2026)
  Official repo: https://github.com/idanshen/Self-Distillation (including 04/07/2026 update:
  on-policy student sampling + per-token forward KL from EMA demonstration-conditioned self-teacher).

Memory-engineered to run cleanly on a single 48GB A6000 GPU (bf16 + 8-bit AdamW + chunked full-vocab KL).
"""

import argparse
from datetime import datetime
import gc
import json
import math
import os
import random
from string import Template
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from data import (
    DynamicPaddingCollator,
    PreTokenizedChatDataset,
    _extract_messages,
    apply_chat_template_safe,
    load_raw_records,
)
from diagnostics import compute_parameter_drift, evaluate_general_probe
from losses import unwrap_backbone_and_head


# Exact official in-context teacher prompt template from idanshen/Self-Distillation/main.py
SDFT_TEACHER_TEMPLATE = Template("""
$orig_content

This is an example for a response to the question:
$output_text

Now answer with a response of your own, including the thinking process.
""")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exact On-Policy SDFT Baseline (Shenfeld et al., 2026)")
    parser.add_argument("--model_path", type=str, required=True, help="Base model path")
    parser.add_argument("--data_path", type=str, required=True, help="Domain dataset (.json/.jsonl)")
    parser.add_argument("--general_probe_path", type=str, default=None, help="Optional general probe for OOD gKL logging")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--exp_name", type=str, required=True)

    parser.add_argument("--num_epochs", type=int, default=2)
    parser.add_argument("--save_every_epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--prompts_per_opt_step", type=int, default=32, help="Official default: 32 prompts per optimizer step")
    parser.add_argument("--gen_batch_size", type=int, default=16, help="Batch size for on-policy rollout generation")
    parser.add_argument("--train_batch_size", type=int, default=2, help="Microbatch size for forward/backward distillation")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Max on-policy completion tokens")
    parser.add_argument("--max_teacher_prompt_tokens", type=int, default=1792)
    parser.add_argument("--temperature", type=float, default=1.0, help="On-policy sampling temperature")
    parser.add_argument("--ema_alpha", type=float, default=0.01, help="Official EMA update rate ref_model_mixup_alpha=0.01")
    parser.add_argument("--skip_first_tokens", type=int, default=3, help="Official num_loss_tokens_to_skip=3")
    parser.add_argument("--logit_chunk_size", type=int, default=512)
    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--attn_implementation", type=str, default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--general_probe_samples", type=int, default=64)
    return parser.parse_args()


def _chunk_fwd_kl_step(
    s_h_c: torch.Tensor,
    s_w: torch.Tensor,
    s_b: torch.Tensor | None,
    t_h_c: torch.Tensor,
    t_w: torch.Tensor,
    t_b: torch.Tensor | None,
) -> torch.Tensor:
    z_s = F.linear(s_h_c, s_w, s_b).float()
    log_p_s = F.log_softmax(z_s, dim=-1)
    with torch.no_grad():
        z_t = F.linear(t_h_c, t_w, t_b).float()
        log_p_t = F.log_softmax(z_t, dim=-1)
    # Per-token forward KL: KL(p_teacher || p_student) (official 04/07/2026 README default)
    return F.kl_div(log_p_s, log_p_t, reduction="none", log_target=True).sum(dim=-1).sum()


def compute_sdft_pair_kl(
    student: nn.Module,
    teacher: nn.Module,
    s_input_ids: torch.Tensor,
    s_attention_mask: torch.Tensor,
    s_comp_mask: torch.Tensor,
    t_input_ids: torch.Tensor,
    t_attention_mask: torch.Tensor,
    t_comp_mask: torch.Tensor,
    logit_chunk_size: int = 512,
) -> tuple[torch.Tensor, int]:
    """
    Computes exact chunked per-token forward KL(p_teacher(.|x_demo, y_<t) || p_student(.|x, y_<t))
    over the aligned on-policy completion tokens.
    """
    n_valid = int(s_comp_mask.sum().item())
    assert n_valid == int(t_comp_mask.sum().item()), f"Mask mismatch: student={n_valid}, teacher={int(t_comp_mask.sum().item())}"
    if n_valid == 0:
        return next(student.parameters()).sum() * 0.0, 0

    with torch.no_grad():
        t_backbone, t_head = unwrap_backbone_and_head(teacher)
        t_out = t_backbone(input_ids=t_input_ids, attention_mask=t_attention_mask, use_cache=False)
        t_h_valid = t_out.last_hidden_state[:, :-1][t_comp_mask].detach()
        del t_out
        t_w, t_b = t_head.weight, getattr(t_head, "bias", None)

    s_backbone, s_head = unwrap_backbone_and_head(student)
    s_out = s_backbone(input_ids=s_input_ids, attention_mask=s_attention_mask, use_cache=False)
    s_h_valid = s_out.last_hidden_state[:, :-1][s_comp_mask]
    del s_out
    s_w, s_b = s_head.weight, getattr(s_head, "bias", None)

    total_kl = torch.zeros((), device=s_h_valid.device, dtype=torch.float32)
    for c0 in range(0, n_valid, logit_chunk_size):
        c1 = min(c0 + logit_chunk_size, n_valid)
        sh_c = s_h_valid[c0:c1]
        th_c = t_h_valid[c0:c1]
        if s_h_valid.requires_grad:
            c_kl = checkpoint(_chunk_fwd_kl_step, sh_c, s_w, s_b, th_c, t_w, t_b, use_reentrant=False)
        else:
            c_kl = _chunk_fwd_kl_step(sh_c, s_w, s_b, th_c, t_w, t_b)
        total_kl = total_kl + c_kl

    return total_kl / n_valid, n_valid


@torch.no_grad()
def update_ema_teacher(student: nn.Module, teacher: nn.Module, alpha: float) -> None:
    if alpha <= 0.0:
        return
    for p_s, p_t in zip(student.parameters(), teacher.parameters()):
        p_t.data.mul_(1.0 - alpha).add_(p_s.data.to(dtype=p_t.dtype), alpha=alpha)


def prepare_sdft_examples(data_path: str, max_samples: int, seed: int) -> list[dict[str, str]]:
    raw = load_raw_records(data_path, max_samples=(max_samples if max_samples > 0 else None), shuffle_seed=seed)
    examples: list[dict[str, str]] = []
    for item in raw:
        msgs = _extract_messages(item)
        # Keep system message if any, last user message as orig_content, assistant message as demo
        sys_text = ""
        user_text = ""
        asst_text = ""
        for m in msgs:
            role = m.get("role", "")
            if role == "system":
                sys_text = str(m.get("content", ""))
            elif role == "user":
                user_text = str(m.get("content", ""))
            elif role == "assistant":
                asst_text = str(m.get("content", ""))
        if not user_text or not asst_text:
            continue
        examples.append({"system": sys_text, "user": user_text, "demo": asst_text})
    return examples


def build_prompt_ids(
    examples: list[dict[str, str]],
    tokenizer: AutoTokenizer,
    max_teacher_prompt_tokens: int,
) -> list[dict[str, list[int]]]:
    items = []
    for ex in examples:
        s_msgs = ([{"role": "system", "content": ex["system"]}] if ex["system"] else []) + [
            {"role": "user", "content": ex["user"]}
        ]
        t_content = SDFT_TEACHER_TEMPLATE.substitute(orig_content=ex["user"], output_text=ex["demo"])
        t_msgs = ([{"role": "system", "content": ex["system"]}] if ex["system"] else []) + [
            {"role": "user", "content": t_content}
        ]
        s_str = apply_chat_template_safe(tokenizer, s_msgs, add_generation_prompt=True)
        t_str = apply_chat_template_safe(tokenizer, t_msgs, add_generation_prompt=True)
        s_ids = tokenizer(s_str, add_special_tokens=False)["input_ids"]
        t_ids = tokenizer(t_str, add_special_tokens=False)["input_ids"]
        if len(t_ids) > max_teacher_prompt_tokens:
            # Truncate middle of teacher prompt if extraordinarily long while keeping suffix
            t_ids = t_ids[: max_teacher_prompt_tokens - 128] + t_ids[-128:]
        items.append({"s_prompt_ids": s_ids, "t_prompt_ids": t_ids})
    return items


def pad_and_mask_group(
    prompt_ids_list: list[list[int]],
    comp_ids_list: list[list[int]],
    pad_id: int,
    skip_first_tokens: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs = [p + c for p, c in zip(prompt_ids_list, comp_ids_list)]
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    comp_mask = torch.zeros((bsz, max_len - 1), dtype=torch.bool)
    for i, (p, c, s) in enumerate(zip(prompt_ids_list, comp_ids_list, seqs)):
        L = len(s)
        input_ids[i, :L] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, :L] = 1
        # Completion token at index k in `s` is predicted at shifted position k - 1
        c_start = len(p) + skip_first_tokens
        c_end = L
        if c_end > c_start:
            comp_mask[i, c_start - 1 : c_end - 1] = True
    return input_ids.to(device, non_blocking=True), attn_mask.to(device, non_blocking=True), comp_mask.to(device, non_blocking=True)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    run_dir = os.path.join(args.output_dir, f"{args.exp_name}+sdft+ema{args.ema_alpha}+ep{args.num_epochs}+{ts}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as cf:
        json.dump(vars(args), cf, indent=2)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    raw_examples = prepare_sdft_examples(args.data_path, args.max_train_samples, args.seed)
    prompt_items = build_prompt_ids(raw_examples, tokenizer, args.max_teacher_prompt_tokens)
    print(f"=== [SDFT] {args.exp_name} | N={len(prompt_items)} | ep={args.num_epochs} | lr={args.learning_rate} | ema={args.ema_alpha} ===")

    general_probe_loader = None
    if args.general_probe_path and os.path.exists(args.general_probe_path):
        gp_ds = PreTokenizedChatDataset(
            args.general_probe_path, tokenizer=tokenizer, max_length=2048,
            max_samples=args.general_probe_samples, shuffle_seed=args.seed,
        )
        if len(gp_ds) > 0:
            general_probe_loader = DataLoader(gp_ds, batch_size=4, shuffle=False, collate_fn=DynamicPaddingCollator(pad_id))

    student = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, attn_implementation=args.attn_implementation, trust_remote_code=True
    ).to(device)
    student.config.use_cache = False
    if args.gradient_checkpointing:
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    teacher = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, attn_implementation=args.attn_implementation, trust_remote_code=True
    ).to(device)
    teacher.eval()
    teacher.requires_grad_(False)

    if args.use_8bit_adam:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(student.parameters(), lr=args.learning_rate, weight_decay=0.0)
    else:
        optimizer = torch.optim.AdamW(student.parameters(), lr=args.learning_rate, weight_decay=0.0)

    steps_per_epoch = math.ceil(len(prompt_items) / args.prompts_per_opt_step)
    total_opt_steps = steps_per_epoch * args.num_epochs
    warmup_steps = int(total_opt_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    metrics_path = os.path.join(run_dir, "stage_metrics.jsonl")
    rng = random.Random(args.seed)
    global_step = 0

    for ep in range(1, args.num_epochs + 1):
        indices = list(range(len(prompt_items)))
        rng.shuffle(indices)
        pbar = tqdm(range(0, len(indices), args.prompts_per_opt_step), desc=f"[SDFT] Epoch {ep}/{args.num_epochs}")

        for b0 in pbar:
            group_idx = indices[b0 : b0 + args.prompts_per_opt_step]
            group = [prompt_items[i] for i in group_idx]

            # 1. On-policy student rollout generation (left-padded, KV cache enabled)
            student.eval()
            student.config.use_cache = True
            rollouts: list[tuple[list[int], list[int], list[int]]] = []
            with torch.no_grad():
                for g0 in range(0, len(group), args.gen_batch_size):
                    sub = group[g0 : g0 + args.gen_batch_size]
                    max_p = max(len(x["s_prompt_ids"]) for x in sub)
                    in_ids = torch.full((len(sub), max_p), pad_id, dtype=torch.long, device=device)
                    in_mask = torch.zeros((len(sub), max_p), dtype=torch.long, device=device)
                    for r_i, x in enumerate(sub):
                        pl = len(x["s_prompt_ids"])
                        in_ids[r_i, max_p - pl :] = torch.tensor(x["s_prompt_ids"], dtype=torch.long, device=device)
                        in_mask[r_i, max_p - pl :] = 1
                    gen_out = student.generate(
                        input_ids=in_ids,
                        attention_mask=in_mask,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=(args.temperature > 0.0),
                        temperature=max(args.temperature, 1e-5),
                        top_p=1.0,
                        eos_token_id=eos_id,
                        pad_token_id=pad_id,
                        use_cache=True,
                    )
                    for r_i, x in enumerate(sub):
                        comp = gen_out[r_i, max_p:].tolist()
                        # Trim after first EOS (keeping EOS token itself)
                        if eos_id in comp:
                            comp = comp[: comp.index(eos_id) + 1]
                        if len(comp) > args.skip_first_tokens + 1:
                            rollouts.append((x["s_prompt_ids"], x["t_prompt_ids"], comp))

            # 2. On-policy per-token forward KL distillation from EMA demonstration-conditioned teacher
            student.config.use_cache = False
            student.train()
            optimizer.zero_grad(set_to_none=True)

            if rollouts:
                n_micro = math.ceil(len(rollouts) / args.train_batch_size)
                step_kl_sum = 0.0
                avg_comp_len = sum(len(r[2]) for r in rollouts) / len(rollouts)
                for m0 in range(0, len(rollouts), args.train_batch_size):
                    mb = rollouts[m0 : m0 + args.train_batch_size]
                    s_in, s_am, s_cm = pad_and_mask_group([x[0] for x in mb], [x[2] for x in mb], pad_id, args.skip_first_tokens, device)
                    t_in, t_am, t_cm = pad_and_mask_group([x[1] for x in mb], [x[2] for x in mb], pad_id, args.skip_first_tokens, device)
                    kl_loss, _ = compute_sdft_pair_kl(
                        student, teacher, s_in, s_am, s_cm, t_in, t_am, t_cm, logit_chunk_size=args.logit_chunk_size
                    )
                    (kl_loss / n_micro).backward()
                    step_kl_sum += float(kl_loss.detach().item())
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update_ema_teacher(student, teacher, args.ema_alpha)
                global_step += 1
                pbar.set_postfix(
                    kl=f"{step_kl_sum/n_micro:.4f}",
                    len=f"{avg_comp_len:.0f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                )

        should_save = (ep == args.num_epochs) or (args.save_every_epochs > 0 and ep % args.save_every_epochs == 0)
        if should_save:
            lbl = "final_model" if ep == args.num_epochs else f"epoch_{ep}"
            sdir = os.path.join(run_dir, lbl)
            os.makedirs(sdir, exist_ok=True)
            student.save_pretrained(sdir, safe_serialization=True)
            tokenizer.save_pretrained(sdir)
            print(f"[Saved SDFT] {sdir}")

            if general_probe_loader is not None:
                diag: dict[str, Any] = {"stage": 0, "epoch": ep, "label": lbl, "method": "sdft", "opt_steps": global_step}
                teacher.to("cpu")
                torch.cuda.empty_cache()
                try:
                    base_tmp = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
                    base_tmp.eval()
                    diag.update(compute_parameter_drift(student, base_tmp))
                    diag.update(evaluate_general_probe(student, base_tmp, general_probe_loader, device, logit_chunk_size=args.logit_chunk_size))
                    del base_tmp
                except torch.cuda.OutOfMemoryError:
                    print(f"[Diag SDFT {lbl}] Skipped GPU OOD probe due to VRAM tightness.")
                gc.collect()
                torch.cuda.empty_cache()
                teacher.to(device)
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(diag) + "\n")
                print(
                    f"[Diag SDFT {lbl}] L2={diag.get('param_l2_diff_global', -1):.2f} | "
                    f"gKL={diag.get('general_kl_base_to_p', -1):.4f} | gNLL_d={diag.get('general_nll_delta', -1):.4f}"
                )

    print(f"=== [DONE SDFT] {run_dir} ===")


if __name__ == "__main__":
    main()
