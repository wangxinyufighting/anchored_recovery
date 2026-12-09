import argparse
from datetime import datetime
import gc
import json
import math
import os
from typing import Any

from accelerate import Accelerator
from accelerate.utils import set_seed
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from data import DynamicPaddingCollator, LengthGroupedDistributedSampler, PreTokenizedChatDataset
from diagnostics import (
    compute_parameter_drift,
    evaluate_domain_probe,
    evaluate_general_probe,
    solve_stage_alpha_equal_kl,
)
from losses import AnchoredStudentWrapper, compute_exact_anchored_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lossless PyTorch+Accelerate Anchored Learning for Post-Hoc LLM Capability Recovery"
    )
    # Core paths
    parser.add_argument("--student_model_path", type=str, required=True, help="Base model path (p_base)")
    parser.add_argument("--teacher_model_path", type=str, required=True, help="Frozen SFT/expert model path (p_sft)")
    parser.add_argument("--data_path", type=str, required=True, help="Target-domain dataset (.json or .jsonl)")
    parser.add_argument("--general_probe_path", type=str, default=None, help="Optional general benchmark (.jsonl/.json) for OOD KL/NLL drift probe")
    parser.add_argument("--output_dir", type=str, default="./outputs", help="Base output directory")
    parser.add_argument("--exp_name", type=str, default="anchored_recovery", help="Experiment run prefix")

    # Continuation & ablation mode
    parser.add_argument(
        "--mode",
        type=str,
        default="anchored",
        choices=["anchored", "static", "oneshot"],
        help=(
            "anchored: multi-stage continuation refreshing ref=student each stage; "
            "static: fixed ref=base at target eta with per-stage optimizer/LR restarts; "
            "oneshot: single-stage fixed ref=base at target eta for T*K total epochs"
        ),
    )
    parser.add_argument("--num_stages", type=int, default=5, help="Number of continuation stages T")
    parser.add_argument("--epochs_per_stage", type=int, default=2, help="Inner epochs K per stage")
    parser.add_argument("--alpha", type=float, default=0.5, help="Per-stage SFT interpolation weight alpha in (0, 1]")
    parser.add_argument(
        "--match_endpoint_eta",
        type=float,
        default=0.0,
        help="Optional target endpoint eta in (0, 1). If > 0 in anchored mode, sets alpha = 1 - (1 - eta)^(1/T).",
    )
    # Stage-level dynamic alpha_t (Equal-KL Continuation)
    parser.add_argument(
        "--stage_alpha_mode",
        type=str,
        default="fixed",
        choices=["fixed", "equal_kl", "cosine_decay"],
        help=(
            "fixed: constant scalar alpha across stages; "
            "equal_kl: solve stage scalar alpha_t on domain_probe so E[KL(q_alpha || p_t)] = delta_stage; "
            "cosine_decay: cosine decay from stage_alpha_max down to stage_alpha_min across stages"
        ),
    )
    parser.add_argument(
        "--stage_kl_delta",
        type=float,
        default=0.0,
        help="Target per-stage KL budget delta_stage (nats/token) for stage_alpha_mode='equal_kl'. If <= 0, auto-calibrates at Stage 0 using --stage_alpha_init.",
    )
    parser.add_argument(
        "--stage_alpha_init",
        type=float,
        default=0.10,
        help="Stage-0 alpha_0 used to auto-calibrate delta_stage when stage_alpha_mode='equal_kl' and stage_kl_delta <= 0",
    )
    parser.add_argument("--stage_alpha_min", type=float, default=0.05, help="Lower bound alpha_min for stage_alpha_mode='equal_kl'")
    parser.add_argument("--stage_alpha_max", type=float, default=0.90, help="Upper bound alpha_max for stage_alpha_mode='equal_kl'")
    parser.add_argument("--stage_alpha_grid_size", type=int, default=21, help="Number of grid points for single-pass Equal-KL solver")
    parser.add_argument("--interp_space", type=str, default="logit", choices=["logit", "prob"])
    parser.add_argument("--beta", type=float, default=0.0, help="0.0=Forward KL, 1.0=Reverse KL, (0,1)=Generalized JSD")
    parser.add_argument("--temperature", type=float, default=1.0, help="Distillation softmax temperature")
    # Token-level adaptive anchoring alpha_t(h)
    parser.add_argument(
        "--token_alpha_mode",
        type=str,
        default="fixed",
        choices=["fixed", "jsd_gate", "entropy_gain", "excess_prob", "kl_trust", "trust_excess"],
        help=(
            "fixed: global scalar alpha; jsd_gate: adapt by JSD(p_ref, p_sft); "
            "entropy_gain: adapt by max(0, H_ref - H_sft); "
            "excess_prob: closed-form max(0, 1 - p_ref(y*)/p_sft(y*)); "
            "kl_trust: closed-form min(1, delta / KL(p_sft || p_ref)); "
            "trust_excess: min(excess_prob, kl_trust)"
        ),
    )
    parser.add_argument("--token_alpha_min", type=float, default=0.05, help="Lower bound alpha_min for non-critical tokens")
    parser.add_argument("--token_alpha_max", type=float, default=0.90, help="Upper bound alpha_max for domain-critical tokens")
    parser.add_argument("--token_alpha_tau", type=float, default=0.15, help="Temperature/scale tau in 1 - exp(-score / tau)")
    parser.add_argument("--token_kl_delta", type=float, default=0.10, help="Per-token trust-region KL budget delta (nats) for kl_trust and trust_excess")

    # Optimization & memory (tuned for 2x48GB GPUs in bf16)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument(
        "--attn_lr_ratio",
        type=float,
        default=1.0,
        help="LR multiplier for attention projections (q/k/v/o_proj); e.g. 0.2 protects general attention while letting MLP adapt",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--logit_chunk_size", type=int, default=256, help="Token chunk size for exact full-vocab lm_head KL")
    parser.add_argument("--use_8bit_adam", action="store_true", help="Use bitsandbytes 8-bit AdamW (for plain DDP without DeepSpeed)")
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Compute AMP dtype (float32 disables AMP for pure fp32 forward/backward)",
    )
    parser.add_argument(
        "--student_dtype",
        type=str,
        default="float32",
        choices=["float32", "bfloat16", "float16"],
        help="Trainable student master-weight dtype (default: float32 to avoid bf16 small-LR underflow)",
    )
    parser.add_argument(
        "--ref_dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Frozen ref/sft model dtype (default: bfloat16 to save ~12GB VRAM even under pure fp32 student training)",
    )
    parser.add_argument(
        "--group_by_length",
        action="store_true",
        help="Use LengthGroupedDistributedSampler instead of standard uniform DistributedSampler",
    )
    parser.add_argument("--attn_implementation", type=str, default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--seed", type=int, default=42)

    # Probe & saving options
    parser.add_argument("--domain_probe_samples", type=int, default=500, help="Samples from target domain for stagewise Table-4 diagnostics")
    parser.add_argument("--general_probe_samples", type=int, default=200, help="Samples from general_probe_path for OOD drift diagnostics")
    parser.add_argument("--probe_batch_size", type=int, default=4)
    parser.add_argument("--log_steps", type=int, default=20)
    parser.add_argument("--save_every_stage", action="store_true", help="Save model checkpoint after every stage (in addition to final_model)")
    return parser.parse_args()


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    attn_lr_ratio: float = 1.0,
    use_8bit_adam: bool = False,
    use_ds_cpu_adam: bool = False,
) -> torch.optim.Optimizer:
    attn_decay, attn_no_decay, other_decay, other_no_decay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        is_attn = any(k in lname for k in ("self_attn", "q_proj", "k_proj", "v_proj", "o_proj"))
        is_no_decay = param.ndim < 2 or "bias" in lname or "norm" in lname
        if is_attn and attn_lr_ratio != 1.0:
            (attn_no_decay if is_no_decay else attn_decay).append(param)
        else:
            (other_no_decay if is_no_decay else other_decay).append(param)

    groups: list[dict[str, Any]] = []
    if other_decay:
        groups.append({"params": other_decay, "lr": lr, "weight_decay": weight_decay})
    if other_no_decay:
        groups.append({"params": other_no_decay, "lr": lr, "weight_decay": 0.0})
    if attn_decay:
        groups.append({"params": attn_decay, "lr": lr * attn_lr_ratio, "weight_decay": weight_decay})
    if attn_no_decay:
        groups.append({"params": attn_no_decay, "lr": lr * attn_lr_ratio, "weight_decay": 0.0})

    if use_ds_cpu_adam:
        from deepspeed.ops.adam import DeepSpeedCPUAdam

        return DeepSpeedCPUAdam(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    if use_8bit_adam:
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)


def load_causal_lm(path: str, dtype: torch.dtype, attn_impl: str) -> torch.nn.Module:
    try:
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation=attn_impl)
    except Exception:
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)


def resolve_schedule(args: argparse.Namespace) -> tuple[int, int, float, float]:
    """Returns (effective_stages, effective_epochs_per_stage, stage_alpha, ideal_eta)."""
    if args.match_endpoint_eta > 0.0:
        ideal_eta = float(args.match_endpoint_eta)
        anchored_alpha = 1.0 - (1.0 - ideal_eta) ** (1.0 / max(args.num_stages, 1))
    else:
        anchored_alpha = float(args.alpha)
        ideal_eta = 1.0 - (1.0 - anchored_alpha) ** args.num_stages

    if args.mode == "anchored":
        return args.num_stages, args.epochs_per_stage, anchored_alpha, ideal_eta
    elif args.mode == "static":
        return args.num_stages, args.epochs_per_stage, ideal_eta, ideal_eta
    elif args.mode == "oneshot":
        return 1, args.num_stages * args.epochs_per_stage, ideal_eta, ideal_eta
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    ref_dtype = dtype_map[args.ref_dtype]
    student_dtype = dtype_map[args.student_dtype]
    mp_map = {"bfloat16": "bf16", "float16": "fp16", "float32": "no"}

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=mp_map[args.torch_dtype],
    )
    if accelerator.state.deepspeed_plugin is not None:
        ds_cfg = accelerator.state.deepspeed_plugin.deepspeed_config
        ds_cfg["train_micro_batch_size_per_gpu"] = args.per_device_train_batch_size
        ds_cfg["gradient_accumulation_steps"] = args.gradient_accumulation_steps
        ds_cfg["train_batch_size"] = (
            args.per_device_train_batch_size * args.gradient_accumulation_steps * accelerator.num_processes
        )
    device = accelerator.device

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    eff_stages, eff_epochs, stage_alpha, ideal_eta = resolve_schedule(args)

    use_equal_kl_stage = args.mode == "anchored" and args.stage_alpha_mode == "equal_kl"
    use_cosine_decay_stage = args.mode == "anchored" and args.stage_alpha_mode == "cosine_decay"
    if args.stage_alpha_mode != "fixed" and args.mode != "anchored":
        accelerator.print(
            f"[Warning] stage_alpha_mode='{args.stage_alpha_mode}' is only active in mode='anchored' (got mode='{args.mode}'); "
            f"falling back to fixed stage_alpha={stage_alpha:.4f}."
        )
    if (use_equal_kl_stage or use_cosine_decay_stage) and args.token_alpha_mode != "fixed":
        accelerator.print(
            f"[Warning] stage_alpha_mode='{args.stage_alpha_mode}' is intended with token_alpha_mode='fixed' "
            f"(got token_alpha_mode='{args.token_alpha_mode}')."
        )

    run_ts = os.environ.get("RUN_TS", datetime.now().strftime("%Y%m%d_%H%M"))
    extra_tag = ""
    if use_equal_kl_stage:
        if args.stage_kl_delta > 0.0:
            extra_tag += f"+equal_kl_d{args.stage_kl_delta:g}"
        else:
            extra_tag += f"+equal_kl_init{args.stage_alpha_init:g}"
    elif use_cosine_decay_stage:
        extra_tag += f"+cosine_{args.stage_alpha_max:g}_to_{args.stage_alpha_min:g}"
    if args.token_alpha_mode in ("jsd_gate", "entropy_gain"):
        extra_tag += f"+{args.token_alpha_mode}_t{args.token_alpha_tau:g}"
    elif args.token_alpha_mode in ("kl_trust", "trust_excess"):
        extra_tag += f"+{args.token_alpha_mode}_d{args.token_kl_delta:g}"
    elif args.token_alpha_mode == "excess_prob":
        extra_tag += "+excess_prob"
    if args.attn_lr_ratio != 1.0:
        extra_tag += f"+attnlr{args.attn_lr_ratio:g}"
    run_name = f"{args.exp_name}+{args.mode}+T{eff_stages}xK{eff_epochs}+a{stage_alpha:.3f}+eta{ideal_eta:.4f}{extra_tag}+{run_ts}"
    run_dir = os.path.join(args.output_dir, run_name)
    metrics_file = os.path.join(run_dir, "stage_metrics.jsonl")

    if accelerator.is_main_process:
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    **vars(args),
                    "effective_stages": eff_stages,
                    "effective_epochs_per_stage": eff_epochs,
                    "stage_alpha": stage_alpha,
                    "ideal_eta": ideal_eta,
                    "world_size": accelerator.num_processes,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        accelerator.print(
            f"[Start] mode={args.mode} | stages={eff_stages} x epochs={eff_epochs} | "
            f"stage_alpha_mode={args.stage_alpha_mode} | base_alpha={stage_alpha:.4f} | ideal_eta={ideal_eta:.4f} | "
            f"global_bs={args.per_device_train_batch_size * args.gradient_accumulation_steps * accelerator.num_processes} | "
            f"student_dtype={args.student_dtype} | amp_dtype={args.torch_dtype} | ref_dtype={args.ref_dtype} | "
            f"group_by_length={args.group_by_length}"
        )
    accelerator.wait_for_everyone()

    # 1. Tokenizer & pre-tokenized datasets
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    collator = DynamicPaddingCollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)

    accelerator.print(f"[Data] Pre-tokenizing target dataset: {args.data_path}")
    train_dataset = PreTokenizedChatDataset(args.data_path, tokenizer=tokenizer, max_length=args.max_length)
    domain_probe_ds = PreTokenizedChatDataset(
        args.data_path, tokenizer=tokenizer, max_length=args.max_length, max_samples=args.domain_probe_samples
    )
    domain_probe_loader = DataLoader(
        domain_probe_ds, batch_size=args.probe_batch_size, shuffle=False, collate_fn=collator
    )

    general_probe_loader = None
    if args.general_probe_path is not None:
        accelerator.print(f"[Data] Pre-tokenizing general probe dataset: {args.general_probe_path}")
        general_probe_ds = PreTokenizedChatDataset(
            args.general_probe_path,
            tokenizer=tokenizer,
            max_length=args.max_length,
            max_samples=args.general_probe_samples,
        )
        general_probe_loader = DataLoader(
            general_probe_ds, batch_size=args.probe_batch_size, shuffle=False, collate_fn=collator
        )

    # 2. Load frozen SFT endpoint & frozen reference model (stay ref_dtype eval on GPU across all stages)
    accelerator.print("[Models] Loading frozen SFT endpoint and initial base reference...")
    sft_model = load_causal_lm(args.teacher_model_path, dtype=ref_dtype, attn_impl=args.attn_implementation)
    sft_model.requires_grad_(False)
    sft_model.eval()
    sft_model.to(device)

    ref_model = load_causal_lm(args.student_model_path, dtype=ref_dtype, attn_impl=args.attn_implementation)
    ref_model.requires_grad_(False)
    ref_model.eval()
    ref_model.to(device)

    # Keep a lightweight CPU copy of base weights for exact base-relative probes
    base_cpu_state = {k: v.detach().cpu().clone() for k, v in ref_model.state_dict().items()}
    current_student_cpu_state: dict[str, torch.Tensor] | None = None

    # 3. Pre-training baseline probe (Base & SFT endpoints on domain + general)
    if accelerator.is_main_process:
        baseline_record: dict[str, Any] = {"stage": -1, "label": "endpoints_baseline"}
        base_dom = evaluate_domain_probe(
            student_model=ref_model,
            ref_model=ref_model,
            sft_model=sft_model,
            probe_loader=domain_probe_loader,
            device=device,
            alpha=stage_alpha,
            temperature=args.temperature,
            interp_space=args.interp_space,
            logit_chunk_size=args.logit_chunk_size,
        )
        baseline_record["base_D0_kl_to_sft"] = base_dom["domain_D_kl_p_to_sft"]
        baseline_record["base_domain_nll"] = base_dom["domain_nll"]
        if general_probe_loader is not None:
            sft_gen = evaluate_general_probe(
                student_model=sft_model,
                base_model=ref_model,
                probe_loader=general_probe_loader,
                device=device,
                temperature=args.temperature,
                logit_chunk_size=args.logit_chunk_size,
            )
            baseline_record.update({f"sft_{k}": v for k, v in sft_gen.items()})
        with open(metrics_file, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(baseline_record) + "\n")
        accelerator.print(f"[Baseline Probe] {json.dumps(baseline_record)}")
    accelerator.wait_for_everyone()

    # 4. Outer continuation stage loop
    active_stage_kl_delta: float | None = args.stage_kl_delta if args.stage_kl_delta > 0.0 else None
    one_minus_cum_eta = 1.0
    stage_alpha_history: list[float] = []

    for stage_t in range(eff_stages):
        stage_alpha_info: dict[str, Any] | None = None
        if use_equal_kl_stage:
            if accelerator.is_main_process:
                stage_alpha_info = solve_stage_alpha_equal_kl(
                    ref_model=ref_model,
                    sft_model=sft_model,
                    probe_loader=domain_probe_loader,
                    device=device,
                    target_kl_delta=active_stage_kl_delta,
                    init_alpha=args.stage_alpha_init,
                    alpha_min=args.stage_alpha_min,
                    alpha_max=args.stage_alpha_max,
                    grid_size=args.stage_alpha_grid_size,
                    temperature=args.temperature,
                    interp_space=args.interp_space,
                    logit_chunk_size=args.logit_chunk_size,
                )
                cur_stage_alpha = float(stage_alpha_info["alpha"])
                active_stage_kl_delta = float(stage_alpha_info["target_kl_delta"])
            else:
                cur_stage_alpha = 0.0
                active_stage_kl_delta = 0.0
            if accelerator.num_processes > 1:
                sync_buf = torch.tensor(
                    [cur_stage_alpha, float(active_stage_kl_delta)],
                    device=device,
                    dtype=torch.float64,
                )
                dist.broadcast(sync_buf, src=0)
                cur_stage_alpha = float(sync_buf[0].item())
                active_stage_kl_delta = float(sync_buf[1].item())
        elif use_cosine_decay_stage:
            if eff_stages <= 1:
                cur_stage_alpha = float(args.stage_alpha_max)
            else:
                progress = stage_t / float(eff_stages - 1)
                cur_stage_alpha = float(
                    args.stage_alpha_min
                    + 0.5 * (args.stage_alpha_max - args.stage_alpha_min) * (1.0 + math.cos(math.pi * progress))
                )
        else:
            cur_stage_alpha = stage_alpha

        stage_alpha_history.append(cur_stage_alpha)
        if args.mode == "anchored":
            one_minus_cum_eta *= (1.0 - cur_stage_alpha)
            cur_cum_eta = 1.0 - one_minus_cum_eta
        else:
            cur_cum_eta = cur_stage_alpha

        accelerator.print(
            f"\n{'=' * 72}\n"
            f"Stage {stage_t + 1}/{eff_stages} | mode={args.mode} | stage_alpha_mode={args.stage_alpha_mode} | "
            f"alpha_t={cur_stage_alpha:.4f} | cum_eta={cur_cum_eta:.4f}\n"
            f"{'=' * 72}"
        )
        if use_equal_kl_stage and accelerator.is_main_process and stage_alpha_info is not None:
            accelerator.print(
                f"[Stage {stage_t} Equal-KL Solver] alpha_t={cur_stage_alpha:.4f} | "
                f"delta_target={stage_alpha_info['target_kl_delta']:.6f} | "
                f"delta_achieved={stage_alpha_info['achieved_kl_delta']:.6f} | "
                f"kl_range=[{stage_alpha_info['kl_at_min']:.6f}, {stage_alpha_info['kl_at_max']:.6f}] | "
                f"clamped={stage_alpha_info['clamped']} | probe_tokens={stage_alpha_info['probe_tokens']}"
            )

        # Build fresh student model in student_dtype (default fp32 master weights) initialized from previous stage
        student_model = load_causal_lm(args.student_model_path, dtype=student_dtype, attn_impl=args.attn_implementation)
        if stage_t > 0 and current_student_cpu_state is not None:
            student_model.load_state_dict(current_student_cpu_state, strict=True)
        student_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        student_model.enable_input_require_grads()
        student_model.train()

        # Wrap student so backbone + chunked lm_head KL execute INSIDE DDP / DeepSpeed forward()
        student_wrapper = AnchoredStudentWrapper(student_model)

        if args.group_by_length:
            sampler = LengthGroupedDistributedSampler(
                lengths=train_dataset.lengths,
                batch_size=args.per_device_train_batch_size,
                num_replicas=accelerator.num_processes,
                rank=accelerator.process_index,
                seed=args.seed + stage_t * 1000,
            )
        else:
            sampler = DistributedSampler(
                train_dataset,
                num_replicas=accelerator.num_processes,
                rank=accelerator.process_index,
                shuffle=True,
                seed=args.seed + stage_t * 1000,
                drop_last=False,
            )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.per_device_train_batch_size,
            sampler=sampler,
            collate_fn=collator,
            num_workers=2,
            pin_memory=True,
        )

        use_ds_cpu_adam = (
            accelerator.state.deepspeed_plugin is not None
            and accelerator.state.deepspeed_plugin.deepspeed_config.get("zero_optimization", {})
            .get("offload_optimizer", {})
            .get("device")
            == "cpu"
        )
        optimizer = build_optimizer(
            student_wrapper,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            attn_lr_ratio=args.attn_lr_ratio,
            use_8bit_adam=args.use_8bit_adam,
            use_ds_cpu_adam=use_ds_cpu_adam,
        )
        # Temporarily offload frozen ref/sft models to CPU during DeepSpeed/DDP init so
        # Stage1And2ZeroOptimizer's temporary flattened_buffer allocation has full GPU headroom.
        ref_model.to("cpu")
        sft_model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Prepare student_wrapper + optimizer first, then attach lr_scheduler to the underlying optimizer
        # and step it explicitly on sync_gradients (works for both plain DDP and DeepSpeed without double-stepping).
        student_wrapper, optimizer = accelerator.prepare(student_wrapper, optimizer)

        ref_model.to(device)
        sft_model.to(device)
        steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
        total_opt_steps = max(steps_per_epoch * eff_epochs, 1)
        warmup_steps = int(total_opt_steps * args.warmup_ratio)
        base_optimizer = optimizer
        while not isinstance(base_optimizer, torch.optim.Optimizer) and hasattr(base_optimizer, "optimizer"):
            base_optimizer = base_optimizer.optimizer
        lr_scheduler = get_cosine_schedule_with_warmup(
            base_optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
        )

        global_step = 0
        running_loss_sum = 0.0
        running_tokens = 0
        grad_accum = args.gradient_accumulation_steps

        for epoch in range(eff_epochs):
            sampler.set_epoch(epoch)
            pbar = tqdm(
                total=len(train_loader),
                desc=f"Stage {stage_t} Epoch {epoch + 1}/{eff_epochs}",
                disable=not accelerator.is_main_process,
            )
            loader_iter = iter(train_loader)
            while True:
                window: list[dict[str, torch.Tensor]] = []
                for _ in range(grad_accum):
                    try:
                        window.append(next(loader_iter))
                    except StopIteration:
                        break
                if not window:
                    break

                # Exact cross-rank, cross-microbatch token-level loss normalization
                is_full_window = len(window) == grad_accum
                if is_full_window:
                    local_window_tokens = sum(int((b["labels"][:, 1:] != -100).sum().item()) for b in window)
                    total_window_tokens = accelerator.reduce(
                        torch.tensor(local_window_tokens, device=device, dtype=torch.float32),
                        reduction="sum",
                    ).clamp(min=1.0)
                    window_scale = float(grad_accum * accelerator.num_processes) / total_window_tokens
                else:
                    window_scale = None

                for batch in window:
                    input_ids = batch["input_ids"].to(device, non_blocking=True)
                    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                    labels = batch["labels"].to(device, non_blocking=True)

                    with accelerator.accumulate(student_wrapper):
                        with accelerator.autocast():
                            loss_sum, n_valid = compute_exact_anchored_loss(
                                student_model=student_wrapper,
                                ref_model=ref_model,
                                sft_model=sft_model,
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                labels=labels,
                                alpha=cur_stage_alpha,
                                beta=args.beta,
                                temperature=args.temperature,
                                interp_space=args.interp_space,
                                logit_chunk_size=args.logit_chunk_size,
                                token_alpha_mode=args.token_alpha_mode,
                                token_alpha_min=args.token_alpha_min,
                                token_alpha_max=args.token_alpha_max,
                                token_alpha_tau=args.token_alpha_tau,
                                token_kl_delta=args.token_kl_delta,
                                return_sum=True,
                            )
                        scaled_loss = (
                            loss_sum * window_scale
                            if window_scale is not None
                            else loss_sum / max(n_valid, 1)
                        )
                        accelerator.backward(scaled_loss)
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(student_wrapper.parameters(), args.max_grad_norm)
                        optimizer.step()
                        if accelerator.sync_gradients:
                            lr_scheduler.step()
                        optimizer.zero_grad()

                    running_loss_sum += float(loss_sum.detach().item())
                    running_tokens += n_valid
                    # Drop autograd graph (AccumulateGrad -> student params) immediately after step
                    del loss_sum, scaled_loss, input_ids, attention_mask, labels
                    pbar.update(1)
                    if accelerator.sync_gradients:
                        global_step += 1
                        if accelerator.is_main_process and global_step % args.log_steps == 0:
                            avg_l = running_loss_sum / max(running_tokens, 1)
                            cur_lr = lr_scheduler.get_last_lr()[0]
                            pbar.set_postfix(loss=f"{avg_l:.4f}", lr=f"{cur_lr:.2e}")
                            running_loss_sum = 0.0
                            running_tokens = 0
            pbar.close()

        accelerator.wait_for_everyone()

        # 5. Stage-boundary mechanism probes (zero extra GPU VRAM!)
        unwrapped_student = accelerator.unwrap_model(student_wrapper).model
        if accelerator.is_main_process:
            stage_metrics: dict[str, Any] = {
                "stage": stage_t,
                "mode": args.mode,
                "stage_alpha_mode": args.stage_alpha_mode,
                "stage_alpha": cur_stage_alpha,
                "cum_eta": cur_cum_eta,
            }
            if stage_alpha_info is not None:
                stage_metrics["stage_kl_delta_target"] = stage_alpha_info["target_kl_delta"]
                stage_metrics["stage_kl_delta_achieved"] = stage_alpha_info["achieved_kl_delta"]
                stage_metrics["stage_alpha_clamped"] = stage_alpha_info["clamped"]
            # (a) Domain probe while ref_model is still p_t
            dom_m = evaluate_domain_probe(
                student_model=unwrapped_student,
                ref_model=ref_model,
                sft_model=sft_model,
                probe_loader=domain_probe_loader,
                device=device,
                alpha=cur_stage_alpha,
                temperature=args.temperature,
                interp_space=args.interp_space,
                logit_chunk_size=args.logit_chunk_size,
                token_alpha_mode=args.token_alpha_mode,
                token_alpha_min=args.token_alpha_min,
                token_alpha_max=args.token_alpha_max,
                token_alpha_tau=args.token_alpha_tau,
                token_kl_delta=args.token_kl_delta,
            )
            stage_metrics.update(dom_m)

            # (b) Temporarily load base weights into ref_model for exact parameter & general-domain drift
            ref_model.load_state_dict(base_cpu_state, strict=True)
            stage_metrics.update(compute_parameter_drift(unwrapped_student, ref_model))
            if general_probe_loader is not None:
                gen_m = evaluate_general_probe(
                    student_model=unwrapped_student,
                    base_model=ref_model,
                    probe_loader=general_probe_loader,
                    device=device,
                    temperature=args.temperature,
                    logit_chunk_size=args.logit_chunk_size,
                )
                stage_metrics.update(gen_m)

            with open(metrics_file, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(stage_metrics) + "\n")
            accelerator.print(f"[Stage {stage_t} Diagnostics] {json.dumps(stage_metrics)}")

            if args.save_every_stage:
                stage_ckpt_dir = os.path.join(run_dir, f"stage_{stage_t}")
                unwrapped_student.save_pretrained(stage_ckpt_dir)
                tokenizer.save_pretrained(stage_ckpt_dir)

        accelerator.wait_for_everyone()

        # 6. Snapshot updated student weights on CPU in full student_dtype and refresh ref_model for next stage
        current_student_cpu_state = {
            k: v.detach().cpu().to(student_dtype).clone() for k, v in unwrapped_student.state_dict().items()
        }
        if args.mode == "anchored":
            ref_model.load_state_dict(current_student_cpu_state, strict=True)
        elif args.mode == "static":
            ref_model.load_state_dict(base_cpu_state, strict=True)

        # Save final model after last stage
        if stage_t == eff_stages - 1 and accelerator.is_main_process:
            final_dir = os.path.join(run_dir, "final_model")
            unwrapped_student.save_pretrained(final_dir)
            tokenizer.save_pretrained(final_dir)
            alpha_summary = ", ".join(f"Stage {i}={a:.4f}" for i, a in enumerate(stage_alpha_history))
            accelerator.print(f"[Summary] Per-stage alpha schedule: {alpha_summary} | final_cum_eta={cur_cum_eta:.4f}")
            accelerator.print(f"[Done] Saved final model to {final_dir}")

        # Cleanly release stage student + DeepSpeed engine + optimizer states before next stage
        accelerator.wait_for_everyone()
        ds_wrapped = getattr(accelerator, "deepspeed_engine_wrapped", None)
        if ds_wrapped is not None and hasattr(ds_wrapped, "engine") and hasattr(ds_wrapped.engine, "destroy"):
            ds_wrapped.engine.destroy()
        elif hasattr(student_wrapper, "destroy"):
            student_wrapper.destroy()
        if hasattr(accelerator, "deepspeed_engine_wrapped"):
            accelerator.deepspeed_engine_wrapped = None
        # Explicitly release GPU storage backing student parameters (already snapshotted to CPU)
        for p in unwrapped_student.parameters():
            p.grad = None
            p.data = torch.empty(0, dtype=p.dtype)
        for b in unwrapped_student.buffers():
            b.data = torch.empty(0, dtype=b.dtype)
        del ds_wrapped, student_wrapper, student_model, unwrapped_student, optimizer, base_optimizer, lr_scheduler
        del train_loader, sampler
        loader_iter = pbar = window = batch = total_window_tokens = window_scale = None
        accelerator.free_memory()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if accelerator.is_main_process and torch.cuda.is_available():
            alloc_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
            resv_gb = torch.cuda.memory_reserved(device) / (1024 ** 3)
            accelerator.print(f"[Stage {stage_t} Cleanup] GPU memory allocated={alloc_gb:.2f} GiB | reserved={resv_gb:.2f} GiB")


if __name__ == "__main__":
    main()
