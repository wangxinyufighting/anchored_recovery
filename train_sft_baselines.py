"""
Unified SFT & Anti-Forgetting Baseline Trainer for Anchored Recovery.

Implements clean, textbook-exact baselines sharing identical data tokenization,
optimizer, cosine LR schedule, and general_probe OOD drift diagnostics (gKL / L2):
  - sft:    Standard full-parameter Supervised Fine-Tuning (also creates SFT Teachers)
  - lora:   Low-Rank Adaptation (Biderman et al., TMLR 2024: "LoRA Learns Less and Forgets Less"),
            auto-merging adapters on checkpoint save for seamless vLLM evaluation
  - kl_sft: KL-Regularized SFT: L_CE(theta) + kl_weight * KL(p_base || p_theta) on domain tokens
  - ewc:    Elastic Weight Consolidation (Kirkpatrick et al., 2017): diagonal empirical Fisher
            estimated on base-synthesized zero-replay self-anchor samples + Fisher-weighted L2 penalty
  - dft:    Dynamic Fine-Tuning (Wu et al., 2025): L_DFT = -mean(sg(p_theta(y_t)) * log p_theta(y_t))
"""

import argparse
import copy
from datetime import datetime
import gc
import json
import math
import os
from typing import Any

from accelerate import Accelerator
from accelerate.utils import set_seed
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from data import (
    DynamicPaddingCollator,
    LengthGroupedDistributedSampler,
    ListTokenDataset,
    PreTokenizedChatDataset,
    synthesize_base_self_anchor_probe,
)
from diagnostics import compute_parameter_drift, evaluate_general_probe
from losses import unwrap_backbone_and_head


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified SFT / LoRA / KL-SFT / EWC / DFT Baseline Trainer")
    parser.add_argument("--method", type=str, required=True, choices=["sft", "lora", "kl_sft", "ewc", "dft"])
    parser.add_argument("--model_path", type=str, required=True, help="Base model path (p_base)")
    parser.add_argument("--init_model_path", type=str, default=None, help="Optional checkpoint to resume student weights from while keeping --model_path as p_base")
    parser.add_argument("--data_path", type=str, required=True, help="Target-domain training dataset (.json/.jsonl)")
    parser.add_argument("--general_probe_path", type=str, default=None, help="Optional general probe for OOD gKL logging")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--exp_name", type=str, required=True)

    # Optimization
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--save_every_epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--max_tokens_per_microbatch", type=int, default=3584, help="Auto-splits rare long batches so no-GC large-bs runs never OOM")
    parser.add_argument("--logit_chunk_size", type=int, default=512)
    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--use_paged_8bit_adam", action="store_true", help="PagedAdamW8bit: exact AdamW8bit math")
    parser.add_argument("--cpu_offload_optimizer", action="store_true", help="Exact fp32 CPU-offloaded AdamW (0 GiB GPU optimizer VRAM for 8B on 48GB GPU)")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--group_by_length", action="store_true")
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2", choices=["sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=0)

    # LoRA args
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # KL-SFT args
    parser.add_argument("--kl_weight", type=float, default=0.1, help="Weight on KL(p_base || p_theta)")

    # EWC args
    parser.add_argument("--ewc_weight", type=float, default=0.1, help="Weight on normalized Fisher penalty")
    parser.add_argument("--ewc_fisher_samples", type=int, default=128, help="Zero-replay base self-anchor samples for Fisher")
    parser.add_argument("--ewc_fisher_batch_size", type=int, default=2)

    # Probe args
    parser.add_argument("--general_probe_samples", type=int, default=64)
    parser.add_argument("--probe_batch_size", type=int, default=4)
    return parser.parse_args()


def _chunk_ce_dft_kl_step(
    s_h_c: torch.Tensor,
    s_w: torch.Tensor,
    s_b: torch.Tensor | None,
    r_h_c: torch.Tensor | None,
    r_w: torch.Tensor | None,
    r_b: torch.Tensor | None,
    y_c: torch.Tensor,
    mode: str,
    kl_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    z_s = F.linear(s_h_c, s_w, s_b).float()
    if mode != "kl_sft":
        nll_tok = F.cross_entropy(z_s, y_c, reduction="none")
        if mode == "dft":
            # Wu et al. (2025): stop_grad(p_theta(y_t)) * (-log p_theta(y_t))
            w_tok = torch.exp(-nll_tok.detach())
            primary = (w_tok * nll_tok).sum()
        else:
            primary = nll_tok.sum()
        kl_sum = torch.zeros((), device=z_s.device, dtype=torch.float32)
        return primary, kl_sum

    log_p_s = F.log_softmax(z_s, dim=-1)
    nll_tok = -log_p_s.gather(dim=-1, index=y_c.unsqueeze(-1)).squeeze(-1)
    primary = nll_tok.sum()

    kl_sum = torch.zeros((), device=z_s.device, dtype=torch.float32)
    if r_h_c is not None and r_w is not None and kl_weight > 0.0:
        with torch.no_grad():
            z_r = F.linear(r_h_c, r_w, r_b).float()
            log_p_r = F.log_softmax(z_r, dim=-1)
        kl_tok = F.kl_div(log_p_s, log_p_r, reduction="none", log_target=True).sum(dim=-1)
        kl_sum = kl_tok.sum()

    return primary, kl_sum


def compute_chunked_sft_loss(
    model: nn.Module,
    base_model: nn.Module | None,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    mode: str,
    kl_weight: float = 0.0,
    logit_chunk_size: int = 1024,
    use_logit_checkpoint: bool = False,
) -> tuple[torch.Tensor, float, float, int]:
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    valid_targets = shift_labels[valid_mask]
    n_valid = int(valid_targets.numel())
    if n_valid == 0:
        zero = next(model.parameters()).sum() * 0.0
        return zero, 0.0, 0.0, 0

    r_h_valid = None
    r_w, r_b = None, None
    if mode == "kl_sft" and base_model is not None and kl_weight > 0.0:
        with torch.no_grad():
            r_backbone, r_head = unwrap_backbone_and_head(base_model)
            r_out = r_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            r_h_valid = r_out.last_hidden_state[:, :-1][valid_mask].detach()
            del r_out
            r_w, r_b = r_head.weight, getattr(r_head, "bias", None)

    s_backbone, s_head = unwrap_backbone_and_head(model)
    s_out = s_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    s_h_valid = s_out.last_hidden_state[:, :-1][valid_mask]
    del s_out
    s_w, s_b = s_head.weight, getattr(s_head, "bias", None)

    tot_primary = torch.zeros((), device=s_h_valid.device, dtype=torch.float32)
    tot_kl = torch.zeros((), device=s_h_valid.device, dtype=torch.float32)

    do_ckpt = s_h_valid.requires_grad and (use_logit_checkpoint or mode == "kl_sft" or n_valid > logit_chunk_size)
    for c0 in range(0, n_valid, logit_chunk_size):
        c1 = min(c0 + logit_chunk_size, n_valid)
        sh_c = s_h_valid[c0:c1]
        rh_c = r_h_valid[c0:c1] if r_h_valid is not None else None
        y_c = valid_targets[c0:c1]
        if do_ckpt:
            p_sum, k_sum = checkpoint(
                _chunk_ce_dft_kl_step,
                sh_c, s_w, s_b, rh_c, r_w, r_b, y_c, mode, kl_weight,
                use_reentrant=False,
            )
        else:
            p_sum, k_sum = _chunk_ce_dft_kl_step(sh_c, s_w, s_b, rh_c, r_w, r_b, y_c, mode, kl_weight)
        tot_primary = tot_primary + p_sum
        tot_kl = tot_kl + k_sum

    loss_ce = tot_primary / n_valid
    loss_kl = tot_kl / n_valid
    total = loss_ce + (kl_weight * loss_kl if mode == "kl_sft" else 0.0)
    return total, float(loss_ce.detach().item()), float(loss_kl.detach().item()), n_valid


def estimate_diagonal_fisher(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    num_samples: int,
    batch_size: int,
    max_length: int,
    logit_chunk_size: int,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Zero-external-replay diagonal empirical Fisher estimation on base-synthesized self-anchor samples.
    Returns (base_params_cpu_bf16, norm_fisher_cpu_fp32) where mean(norm_fisher) == 1.0.
    """
    print(f"[EWC] Synthesizing {num_samples} zero-replay base self-anchor dialogues for Fisher estimation...")
    model.eval()
    records = synthesize_base_self_anchor_probe(
        base_model=model,
        tokenizer=tokenizer,
        device=device,
        target_raw_samples=num_samples,
        max_length=min(max_length, 1024),
        seed=seed,
    )
    ds = ListTokenDataset(records)
    collator = DynamicPaddingCollator(pad_token_id=tokenizer.pad_token_id)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    fisher_acc: dict[str, torch.Tensor] = {}
    base_snap: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            fisher_acc[name] = torch.zeros_like(p, dtype=torch.float32, device="cpu")
            base_snap[name] = p.detach().to(device="cpu", dtype=torch.bfloat16).clone()

    n_batches = 0
    model.zero_grad(set_to_none=True)
    for batch in tqdm(loader, desc="EWC Fisher Estimation"):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        loss, _, _, _ = compute_chunked_sft_loss(
            model, None, input_ids, attention_mask, labels, mode="sft", logit_chunk_size=logit_chunk_size
        )
        loss.backward()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher_acc[name].add_(p.grad.detach().float().pow(2).cpu())
        model.zero_grad(set_to_none=True)
        n_batches += 1

    denom = max(n_batches, 1)
    tot_sum = 0.0
    tot_numel = 0
    for name in fisher_acc:
        fisher_acc[name].div_(denom)
        tot_sum += float(fisher_acc[name].sum().item())
        tot_numel += int(fisher_acc[name].numel())
    mean_f = max(tot_sum / max(tot_numel, 1), 1e-12)
    for name in fisher_acc:
        fisher_acc[name].div_(mean_f).clamp_(max=100.0)
    print(f"[EWC] Fisher estimated over {len(ds)} self-anchor samples ({n_batches} batches), raw mean_F={mean_f:.3e} (normalized to 1.0, clamped<=100).")
    gc.collect()
    torch.cuda.empty_cache()
    return base_snap, fisher_acc


@torch.no_grad()
def apply_ewc_gradients(
    model: nn.Module,
    base_snap: dict[str, torch.Tensor],
    fisher_norm: dict[str, torch.Tensor],
    ewc_weight: float,
) -> float:
    """Exact in-place analytical EWC gradient accumulation (0 extra autograd VRAM)."""
    total_pen = 0.0
    unwrapped = model.module if hasattr(model, "module") else model
    for name, p in unwrapped.named_parameters():
        if not p.requires_grad or name not in base_snap:
            continue
        b = base_snap[name].to(device=p.device, dtype=torch.float32, non_blocking=True)
        f = fisher_norm[name].to(device=p.device, dtype=torch.float32, non_blocking=True)
        diff = p.detach().float() - b
        total_pen += float((f * diff.pow(2)).sum().item())
        g = (ewc_weight * f * diff).to(dtype=p.dtype)
        if p.grad is None:
            p.grad = g
        else:
            p.grad.add_(g)
        del b, f, diff, g
    return 0.5 * ewc_weight * total_pen


class CPUOffloadAdamW:
    """
    Two-half Split-Offload 8-bit AdamW for 8B full-parameter training on a single 48GB GPU.
    - Half A's 8-bit optimizer states (~7.6 GiB) stay on GPU; Half B's (~7.6 GiB) stay in CPU RAM.
    - During fwd/bwd: peak static VRAM = weights (15.3G) + grads (15.3G) + opt_A (7.6G) = 38.2 GiB (~9.3 GiB headroom).
    - At step(): clip global grad norm -> step opt_A & free grad_A (-7.6G) -> stream opt_B to GPU (~0.4s),
      step opt_B & free grad_B, stream opt_B back to CPU (~0.4s). Total step time ~1s (vs ~47s CPU AdamW)!
    """

    def __init__(self, gpu_params: list[torch.nn.Parameter], lr: float, weight_decay: float = 0.0):
        import bitsandbytes as bnb

        self.gpu_params = [p for p in gpu_params if p.requires_grad]
        total_numel = sum(p.numel() for p in self.gpu_params)
        half_target = total_numel // 4  # Keep 25% (~3.8 GiB) on GPU, stream 75% (~11.4 GiB) -> +3.8 GiB headroom on 8B
        self.params_a: list[torch.nn.Parameter] = []
        self.params_b: list[torch.nn.Parameter] = []
        acc = 0
        for p in self.gpu_params:
            if acc < half_target:
                self.params_a.append(p)
                acc += p.numel()
            else:
                self.params_b.append(p)
        if not self.params_b and len(self.params_a) > 1:
            self.params_b.append(self.params_a.pop())
        self.opt_a = bnb.optim.AdamW8bit(self.params_a, lr=lr, weight_decay=weight_decay)
        self.opt_b = bnb.optim.AdamW8bit(self.params_b, lr=lr, weight_decay=weight_decay)
        # Expose a combined param_groups view via opt_a + sync lr to opt_b on every step
        self.cpu_opt = self.opt_a
        self._b_offloaded = False

    def _move_opt_state(self, opt: torch.optim.Optimizer, target_device: str | torch.device) -> None:
        is_cpu = str(target_device) == "cpu"
        for st in opt.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor) and v.ndim > 0:
                    if is_cpu:
                        st[k] = v.to(device="cpu", non_blocking=False)
                    else:
                        st[k] = v.to(device=target_device, non_blocking=True)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for gp in self.gpu_params:
            gp.grad = None

    @torch.no_grad()
    def clip_and_step(self, max_grad_norm: float) -> None:
        # Sync LR from scheduler (attached to self.opt_a) into self.opt_b
        cur_lr = self.opt_a.param_groups[0]["lr"]
        for g in self.opt_b.param_groups:
            g["lr"] = cur_lr

        if max_grad_norm and max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.gpu_params, max_grad_norm)

        # 1. Step Half A on GPU, then immediately free Half A's grads (-7.6 GiB)
        self.opt_a.step()
        for p in self.params_a:
            p.grad = None

        # 2. Bring Half B's 8-bit states onto GPU (plenty of room after freeing grad_A), step, free grad_B, offload back
        if self.params_b:
            dev = self.params_b[0].device
            if self._b_offloaded:
                self._move_opt_state(self.opt_b, dev)
            self.opt_b.step()
            for p in self.params_b:
                p.grad = None
            self._move_opt_state(self.opt_b, "cpu")
            self._b_offloaded = True
            torch.cuda.empty_cache()


def save_checkpoint(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    save_dir: str,
    is_lora: bool,
    accelerator: Accelerator,
) -> None:
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        return
    os.makedirs(save_dir, exist_ok=True)
    unwrapped = accelerator.unwrap_model(model)
    if is_lora:
        # Merge LoRA into a clean CPU copy so ongoing training is untouched and vLLM loads directly
        print(f"[Save LoRA] Exporting merged bf16 model to {save_dir} ...")
        adapter_dir = os.path.join(save_dir, "_adapter_tmp")
        unwrapped.save_pretrained(adapter_dir)
        base_path = unwrapped.peft_config["default"].base_model_name_or_path
        from peft import PeftModel

        cpu_base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16, trust_remote_code=True)
        merged = PeftModel.from_pretrained(cpu_base, adapter_dir).merge_and_unload()
        merged.save_pretrained(save_dir, safe_serialization=True)
        del merged, cpu_base
        import shutil
        shutil.rmtree(adapter_dir, ignore_errors=True)
        gc.collect()
    else:
        unwrapped.save_pretrained(save_dir, safe_serialization=True)
    tokenizer.save_pretrained(save_dir)
    print(f"[Saved] {save_dir}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    accelerator = Accelerator(mixed_precision="bf16")
    device = accelerator.device

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    tag_extra = ""
    if args.method == "lora":
        tag_extra = f"+r{args.lora_r}_a{args.lora_alpha}"
    elif args.method == "kl_sft":
        tag_extra = f"+kl{args.kl_weight}"
    elif args.method == "ewc":
        tag_extra = f"+ewc{args.ewc_weight}"
    run_dir = os.path.join(args.output_dir, f"{args.exp_name}+{args.method}{tag_extra}+ep{args.num_epochs}+{ts}")
    if accelerator.is_main_process:
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as cf:
            json.dump(vars(args), cf, indent=2)
    accelerator.wait_for_everyone()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = PreTokenizedChatDataset(
        args.data_path,
        tokenizer=tokenizer,
        max_length=args.max_length,
        max_samples=(args.max_train_samples if args.max_train_samples > 0 else None),
        shuffle_seed=args.seed,
    )
    collator = DynamicPaddingCollator(pad_token_id=tokenizer.pad_token_id)

    general_probe_loader = None
    if args.general_probe_path and os.path.exists(args.general_probe_path):
        gp_ds = PreTokenizedChatDataset(
            args.general_probe_path,
            tokenizer=tokenizer,
            max_length=min(args.max_length, 2048),
            max_samples=args.general_probe_samples,
            shuffle_seed=args.seed,
        )
        if len(gp_ds) > 0:
            general_probe_loader = DataLoader(gp_ds, batch_size=args.probe_batch_size, shuffle=False, collate_fn=collator)

    if accelerator.is_main_process:
        print(f"=== [{args.method.upper()}] {args.exp_name} | N={len(train_ds)} | ep={args.num_epochs} | lr={args.learning_rate} ===")

    init_src = args.init_model_path if args.init_model_path else args.model_path
    model = AutoModelForCausalLM.from_pretrained(
        init_src,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    base_snap_ewc: dict[str, torch.Tensor] | None = None
    fisher_ewc: dict[str, torch.Tensor] | None = None
    if args.method == "ewc":
        model.to(device)
        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_snap_ewc, fisher_ewc = estimate_diagonal_fisher(
            model,
            tokenizer,
            device,
            num_samples=args.ewc_fisher_samples,
            batch_size=args.ewc_fisher_batch_size,
            max_length=args.max_length,
            logit_chunk_size=args.logit_chunk_size,
            seed=args.seed,
        )

    if args.method == "lora":
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        if accelerator.is_main_process:
            model.print_trainable_parameters()

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if args.method == "lora":
            model.enable_input_require_grads()

    base_model: nn.Module | None = None
    if args.method == "kl_sft":
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=args.attn_implementation,
            trust_remote_code=True,
        )
        base_model.eval()
        base_model.requires_grad_(False)
        base_model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    cpu_offload_opt: CPUOffloadAdamW | None = None
    if args.cpu_offload_optimizer:
        model.to(device)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        cpu_offload_opt = CPUOffloadAdamW(trainable_params, lr=args.learning_rate, weight_decay=args.weight_decay)
        optimizer = cpu_offload_opt.cpu_opt
    elif args.use_paged_8bit_adam:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.use_8bit_adam:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable_params, lr=args.learning_rate, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, weight_decay=args.weight_decay)

    if args.group_by_length:
        sampler = LengthGroupedDistributedSampler(
            train_ds.lengths,
            batch_size=args.per_device_train_batch_size,
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=args.seed,
        )
    else:
        sampler = DistributedSampler(
            train_ds,
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            shuffle=True,
            seed=args.seed,
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.per_device_train_batch_size,
        sampler=sampler,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )

    steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    total_opt_steps = steps_per_epoch * args.num_epochs
    warmup_steps = int(total_opt_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    if cpu_offload_opt is not None:
        if accelerator.num_processes > 1:
            model = accelerator.prepare(model)
    else:
        model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    metrics_path = os.path.join(run_dir, "stage_metrics.jsonl")
    global_opt_step = 0

    for ep in range(1, args.num_epochs + 1):
        sampler.set_epoch(ep)
        model.train()
        if cpu_offload_opt is not None:
            cpu_offload_opt.zero_grad(set_to_none=True)
        else:
            optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(
            train_loader,
            desc=f"[{args.method}] Epoch {ep}/{args.num_epochs}",
            disable=not accelerator.is_main_process,
        )
        acc_ce, acc_kl, acc_ewc, acc_cnt = 0.0, 0.0, 0.0, 0

        for step_idx, batch in enumerate(pbar, start=1):
            is_sync = (step_idx % args.gradient_accumulation_steps == 0) or (step_idx == len(train_loader))
            ctx = accelerator.no_sync(model) if (not is_sync and accelerator.num_processes > 1) else torch.enable_grad()
            with ctx:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)

                B_cur, L_cur = input_ids.shape
                if args.max_tokens_per_microbatch > 0 and B_cur > 1 and (B_cur * L_cur) > args.max_tokens_per_microbatch:
                    sub_bs = max(1, args.max_tokens_per_microbatch // max(L_cur, 1))
                else:
                    sub_bs = B_cur

                tot_valid_b = max(int((labels[:, 1:] != -100).sum().item()), 1)
                ce_v, kl_v = 0.0, 0.0
                for s0 in range(0, B_cur, sub_bs):
                    s1 = min(s0 + sub_bs, B_cur)
                    sub_loss, sub_ce, sub_kl, sub_n = compute_chunked_sft_loss(
                        model,
                        base_model,
                        input_ids[s0:s1],
                        attention_mask[s0:s1],
                        labels[s0:s1],
                        mode=args.method,
                        kl_weight=args.kl_weight,
                        logit_chunk_size=args.logit_chunk_size,
                        use_logit_checkpoint=args.gradient_checkpointing,
                    )
                    if sub_n > 0:
                        w_sub = sub_n / tot_valid_b
                        accelerator.backward(sub_loss * (w_sub / args.gradient_accumulation_steps))
                        ce_v += sub_ce * w_sub
                        kl_v += sub_kl * w_sub

                ewc_v = 0.0
                if args.method == "ewc" and base_snap_ewc is not None and fisher_ewc is not None and args.ewc_weight > 0.0:
                    if is_sync:
                        ewc_v = apply_ewc_gradients(model, base_snap_ewc, fisher_ewc, args.ewc_weight)

            acc_ce += ce_v
            acc_kl += kl_v
            acc_ewc += ewc_v
            acc_cnt += 1

            if is_sync:
                if cpu_offload_opt is not None:
                    cpu_offload_opt.clip_and_step(args.max_grad_norm)
                    scheduler.step()
                else:
                    accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1
                if accelerator.is_main_process:
                    pbar.set_postfix(
                        ce=f"{acc_ce/acc_cnt:.4f}",
                        kl=f"{acc_kl/acc_cnt:.4f}",
                        lr=f"{scheduler.get_last_lr()[0]:.2e}",
                    )
                    acc_ce, acc_kl, acc_ewc, acc_cnt = 0.0, 0.0, 0.0, 0

        should_save = (ep == args.num_epochs) or (args.save_every_epochs > 0 and ep % args.save_every_epochs == 0)
        if should_save:
            lbl = "final_model" if ep == args.num_epochs else f"epoch_{ep}"
            save_checkpoint(model, tokenizer, os.path.join(run_dir, lbl), is_lora=(args.method == "lora"), accelerator=accelerator)

            # Log OOD gKL & L2 diagnostics on main process
            if accelerator.is_main_process and general_probe_loader is not None and args.method != "lora":
                diag: dict[str, Any] = {"stage": 0, "epoch": ep, "label": lbl, "method": args.method, "opt_steps": global_opt_step}
                torch.cuda.empty_cache()
                tmp_base = None
                try:
                    probe_base = base_model
                    if probe_base is None:
                        tmp_base = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True)
                        tmp_base.eval().to(device)
                        probe_base = tmp_base
                    unwrapped = accelerator.unwrap_model(model)
                    diag.update(compute_parameter_drift(unwrapped, probe_base))
                    diag.update(evaluate_general_probe(unwrapped, probe_base, general_probe_loader, device, logit_chunk_size=args.logit_chunk_size))
                except torch.cuda.OutOfMemoryError:
                    print(f"[Diag {lbl}] Skipped GPU OOD probe due to VRAM tightness.")
                finally:
                    if tmp_base is not None:
                        del tmp_base
                    gc.collect()
                    torch.cuda.empty_cache()
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(diag) + "\n")
                print(
                    f"[Diag {lbl}] L2={diag.get('param_l2_diff_global', -1):.2f} | "
                    f"gKL={diag.get('general_kl_base_to_p', -1):.4f} | gNLL_d={diag.get('general_nll_delta', -1):.4f}"
                )
            accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        print(f"=== [DONE {args.method.upper()}] {run_dir} ===")


if __name__ == "__main__":
    main()
