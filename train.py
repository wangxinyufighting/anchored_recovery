import argparse
import ctypes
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

from data import (
    DynamicPaddingCollator,
    LengthGroupedDistributedSampler,
    ListTokenDataset,
    PreTokenizedChatDataset,
    build_stratified_domain_probe,
    synthesize_base_self_anchor_probe,
    tokenize_messages,
)
from diagnostics import (
    calibrate_thermo_equal_kl,
    calibrate_tmsc_stage0,
    compute_parameter_drift,
    evaluate_domain_probe,
    evaluate_general_probe,
    filter_ood_self_anchor_samples,
    solve_stage_alpha_equal_kl,
    solve_stage_alpha_thermo_equal_kl,
    solve_stage_alpha_tmsc,
)
from losses import (
    AnchoredStudentWrapper,
    compute_exact_anchored_loss,
    compute_exact_ref_kl_loss,
    extract_frozen_hidden_states,
    unwrap_backbone_and_head,
)


def _malloc_trim() -> None:
    """Return freed glibc heap arenas to the OS (prevents cgroup OOM across multi-stage 8B+ runs)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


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
    # Stage-level dynamic alpha_t
    parser.add_argument(
        "--stage_alpha_mode",
        type=str,
        default="fixed",
        choices=["fixed", "equal_kl", "cosine_decay", "thermo_equal_kl", "uniform_eta", "tmsc"],
        help=(
            "fixed: constant scalar alpha across stages; "
            "equal_kl: open-loop Equal-KL solver on domain_probe; "
            "cosine_decay: cosine decay from stage_alpha_max down to stage_alpha_min across stages; "
            "thermo_equal_kl: Closed-Loop Thermodynamic Equal-KL Continuation (equal Fisher-Rao arc-length to D_target(eta*)); "
            "uniform_eta: zero-cost analytical equal-step limit alpha_t = (eta*/T) / (1 - t*eta*/T); "
            "tmsc: Thermodynamic Marginal-Surplus Continuation (zero-external-data, zero-preset-eta* closed-loop Pareto continuation)"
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
    parser.add_argument("--stage_alpha_min", type=float, default=0.05, help="Lower bound alpha_min for dynamic stage alpha modes")
    parser.add_argument("--stage_alpha_max", type=float, default=0.90, help="Upper bound alpha_max for dynamic stage alpha modes")
    parser.add_argument("--stage_alpha_grid_size", type=int, default=21, help="Number of grid points for single-pass stage alpha solvers")
    parser.add_argument(
        "--thermo_target_eta",
        type=float,
        default=0.90,
        help="Target endpoint eta* in (0, 1) for stage_alpha_mode='thermo_equal_kl' and 'uniform_eta'",
    )
    parser.add_argument(
        "--thermo_tail_quantile",
        type=float,
        default=0.95,
        help="Stage-0 percentile Q_q of KL(p_0 || p_sft) used to set tail-outlier damping tau_cap in thermo_equal_kl",
    )
    parser.add_argument(
        "--thermo_debt_cap",
        type=float,
        default=1.5,
        help="Debt cap kappa limiting per-stage Fisher-Rao arc-length step <= kappa * Delta L_0 in thermo_equal_kl",
    )
    parser.add_argument(
        "--stage_lr_scale_min",
        type=float,
        default=0.25,
        help="Minimum peak-LR multiplier when scaling stage LR in thermo_equal_kl and tmsc (1.0 disables stage LR scaling)",
    )
    parser.add_argument(
        "--stage_step_scale_min",
        type=float,
        default=1.0,
        help="Minimum inner optimizer-step budget multiplier in tmsc scaled by Fisher-Rao sqrt(D_step / D_step_0) (1.0 disables; e.g. 0.35 caps late small-step stages to ~1.4 epochs)",
    )
    # TMSC (Thermodynamic Marginal-Surplus Continuation) parameters
    parser.add_argument(
        "--tmsc_pacing_mode",
        type=str,
        default="geometric",
        choices=["geometric", "linear"],
        help="TMSC continuation pacing: geometric (1-(1-alpha_eq)^(1/R), default) or linear (alpha_eq/R, legacy)",
    )
    parser.add_argument("--self_anchor_samples", type=int, default=128, help="Target number of kept held-out OOD self-anchor probe dialogues for TMSC")
    parser.add_argument("--self_anchor_trim_ratio", type=float, default=0.10, help="Top fraction of SFT-divergent self-anchor dialogues to drop at Stage 0")
    parser.add_argument(
        "--self_anchor_reg_weight",
        type=float,
        default=0.0,
        help="Weight lambda_sa for stage-local self-anchor tangent-space KL regularization KL(p_t || p_theta) on a disjoint synthesized self-anchor split (0.0 disables)",
    )
    parser.add_argument(
        "--self_anchor_reg_samples",
        type=int,
        default=256,
        help="Number of disjoint kept self-anchor dialogues reserved for training regularization when --self_anchor_reg_weight > 0",
    )
    parser.add_argument(
        "--self_anchor_reg_batch_size",
        type=int,
        default=2,
        help="Per-device batch size for the self-anchor regularization microbatch executed once per optimizer step",
    )
    parser.add_argument("--tmsc_ema_rho", type=float, default=0.5, help="EMA update rate rho for cross-domain interference susceptibility mu_bar")
    parser.add_argument("--tmsc_surplus_eps", type=float, default=1e-3, help="Early-stop threshold eps_surplus (nats/token) on max net continual-learning surplus")
    parser.add_argument("--tmsc_debt_cap", type=float, default=1.5, help="Debt-dump ceiling kappa limiting per-stage global e-geodesic step <= kappa * Delta eta_0 in TMSC")
    parser.add_argument("--tmsc_alpha_min", type=float, default=0.02, help="Lower bound alpha_min for TMSC stage solver")
    parser.add_argument("--tmsc_alpha_max", type=float, default=0.98, help="Upper bound alpha_max for TMSC stage solver")
    parser.add_argument("--interp_space", type=str, default="logit", choices=["logit", "prob", "power"])
    parser.add_argument("--amid_alpha", type=float, default=0.5, help="Alpha parameter for AMiD power-mean assistant distribution (interp_space='power')")
    parser.add_argument("--beta", type=float, default=0.0, help="0.0=Forward KL, 1.0=Reverse KL, (0,1)=Generalized JSD")
    parser.add_argument("--temperature", type=float, default=1.0, help="Distillation softmax temperature")
    # Baseline-specific options (Quadrants 2, 3, 4: Post-SFT Base-KL, L2-SP, TAID, AMiD)
    parser.add_argument("--init_from_teacher", action="store_true", help="Initialize Stage-0 student from --teacher_model_path (for Post-SFT Base-KL recovery)")
    parser.add_argument("--l2_sp_weight", type=float, default=0.0, help="Explicit L2-SP parameter regularization weight lambda * ||theta - theta_base||_2^2 / 2")
    parser.add_argument(
        "--online_kd_mode",
        type=str,
        default="none",
        choices=["none", "taid", "amid"],
        help="Online assistant distillation baselines: taid (ICLR'25 adaptive logit mix) or amid (ICLR'26 alpha-mixture)",
    )
    parser.add_argument("--taid_t_start", type=float, default=0.4, help="Initial interpolation t_0 for TAID / AMiD")
    parser.add_argument("--taid_t_end", type=float, default=1.0, help="Final interpolation t_end for TAID / AMiD")
    parser.add_argument("--taid_alpha", type=float, default=5e-4, help="Adaptive step size alpha for TAID t_n momentum update")
    parser.add_argument("--taid_beta", type=float, default=0.99, help="Momentum coefficient beta for TAID relative progress m_n")
    parser.add_argument("--save_every_epochs", type=int, default=0, help="If > 0 in oneshot mode, probe & save epoch_{e} checkpoint every K epochs")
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
    parser.add_argument("--cpu_offload_optimizer", action="store_true", help="3-split 8-bit AdamW offloading 70-75% of states to CPU RAM for single-GPU 8B training")
    parser.add_argument("--offload_frozen_to_cpu", action="store_true", help="Stream frozen ref/sft backbones from CPU per super-window (100% lossless, enables 8B TMSC on 1x48GB GPU)")
    parser.add_argument("--frozen_prefetch_windows", type=int, default=32, help="Number of optimizer windows to prefetch per CPU->GPU frozen-model transfer when --offload_frozen_to_cpu is set")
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
    parser.add_argument(
        "--save_dtype",
        type=str,
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Dtype used when saving stage/final checkpoints to disk (auto keeps student_dtype; bfloat16 halves disk footprint for fp32 master training)",
    )
    parser.add_argument(
        "--resume_from_dir",
        type=str,
        default=None,
        help="Optional previous anchored run directory containing stage_{resume_stage}/, stage_metrics.jsonl, and optional self_anchor_probe.jsonl",
    )
    parser.add_argument(
        "--resume_stage",
        type=int,
        default=-1,
        help="Last completed stage index in --resume_from_dir (e.g. 8 loads stage_8 as starting student/ref and continues from stage_9)",
    )
    return parser.parse_args()


class SplitOffloadAdamW8bit:
    """100% exact 8-bit AdamW keeping 25% of states on GPU and streaming the remaining 75% in 2 CPU shards (~1s overhead)."""

    def __init__(
        self,
        gpu_params: list[torch.nn.Parameter],
        lr: float,
        weight_decay: float = 0.0,
        gpu_frac: float = 0.25,
        offload_chunks: int = 2,
    ):
        import bitsandbytes as bnb

        self.gpu_params = [p for p in gpu_params if p.requires_grad]
        total_numel = sum(p.numel() for p in self.gpu_params)
        keep_target = int(total_numel * gpu_frac)
        self.params_a: list[torch.nn.Parameter] = []
        rem_params: list[torch.nn.Parameter] = []
        acc = 0
        for p in self.gpu_params:
            if acc < keep_target:
                self.params_a.append(p)
                acc += p.numel()
            else:
                rem_params.append(p)
        if not self.params_a and rem_params:
            self.params_a.append(rem_params.pop(0))
        self.opt_a = bnb.optim.AdamW8bit(self.params_a, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8)

        n_chunks = max(1, int(offload_chunks))
        rem_numel = sum(p.numel() for p in rem_params)
        chunk_target = max(1, (rem_numel + n_chunks - 1) // n_chunks)
        self.offload_groups: list[list[torch.nn.Parameter]] = []
        cur_grp: list[torch.nn.Parameter] = []
        cur_n = 0
        for p in rem_params:
            if cur_grp and cur_n >= chunk_target and len(self.offload_groups) < n_chunks - 1:
                self.offload_groups.append(cur_grp)
                cur_grp = []
                cur_n = 0
            cur_grp.append(p)
            cur_n += p.numel()
        if cur_grp:
            self.offload_groups.append(cur_grp)
        self.offload_opts = [
            bnb.optim.AdamW8bit(grp, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8)
            for grp in self.offload_groups
        ]
        self._offloaded = [False] * len(self.offload_opts)

    def _move_state(self, opt: torch.optim.Optimizer, target_device: str | torch.device) -> None:
        is_cpu = str(target_device) == "cpu"
        for st in opt.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor) and v.ndim > 0:
                    if is_cpu:
                        t_cpu = v.to(device="cpu", non_blocking=False)
                        st[k] = t_cpu.pin_memory() if torch.cuda.is_available() else t_cpu
                    else:
                        st[k] = v.to(device=target_device, non_blocking=True)

    def zero_grad(self) -> None:
        for gp in self.gpu_params:
            gp.grad = None

    @torch.no_grad()
    def step_with_clip(self, max_grad_norm: float) -> None:
        if max_grad_norm and max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.gpu_params, max_grad_norm)
        self.opt_a.step()
        for p in self.params_a:
            p.grad = None
        if self.offload_opts:
            cur_lr = self.opt_a.param_groups[0]["lr"]
            for idx, (grp, opt_k) in enumerate(zip(self.offload_groups, self.offload_opts)):
                for g in opt_k.param_groups:
                    g["lr"] = cur_lr
                dev = grp[0].device
                if self._offloaded[idx]:
                    self._move_state(opt_k, dev)
                opt_k.step()
                for p in grp:
                    p.grad = None
                self._move_state(opt_k, "cpu")
                self._offloaded[idx] = True
            torch.cuda.empty_cache()

    def release(self) -> None:
        self.opt_a.state.clear()
        for opt_k in self.offload_opts:
            opt_k.state.clear()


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


def save_checkpoint_with_dtype(
    model: torch.nn.Module,
    tokenizer: Any,
    out_dir: str,
    save_dtype: torch.dtype,
    student_dtype: torch.dtype,
) -> None:
    if save_dtype == student_dtype:
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        return
    save_sd = {k: v.detach().cpu().to(save_dtype) for k, v in model.state_dict().items()}
    dtype_str = str(save_dtype).replace("torch.", "")
    model.save_pretrained(out_dir, state_dict=save_sd)
    tokenizer.save_pretrained(out_dir)
    cfg_path = os.path.join(out_dir, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as cf:
            cfg_data = json.load(cf)
        if "dtype" in cfg_data:
            cfg_data["dtype"] = dtype_str
        if "torch_dtype" in cfg_data or "dtype" not in cfg_data:
            cfg_data["torch_dtype"] = dtype_str
        with open(cfg_path, "w", encoding="utf-8") as cf:
            json.dump(cfg_data, cf, indent=2, ensure_ascii=False)
    del save_sd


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
    save_dtype = student_dtype if args.save_dtype == "auto" else dtype_map[args.save_dtype]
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
    start_stage = 0
    resume_ckpt_dir: str | None = None
    resume_metrics_path: str | None = None
    resume_sa_path: str | None = None
    if args.resume_from_dir is not None:
        if args.mode != "anchored":
            raise ValueError(f"--resume_from_dir is only supported in mode='anchored' (got mode='{args.mode}').")
        if not (0 <= args.resume_stage < eff_stages - 1):
            raise ValueError(
                f"--resume_stage must satisfy 0 <= resume_stage < num_stages - 1 "
                f"(got resume_stage={args.resume_stage}, num_stages={eff_stages})."
            )
        resume_ckpt_dir = os.path.join(args.resume_from_dir, f"stage_{args.resume_stage}")
        resume_metrics_path = os.path.join(args.resume_from_dir, "stage_metrics.jsonl")
        if not os.path.isdir(resume_ckpt_dir):
            raise FileNotFoundError(f"Resume checkpoint directory not found: {resume_ckpt_dir}")
        if not os.path.isfile(resume_metrics_path):
            raise FileNotFoundError(f"Resume stage_metrics.jsonl not found: {resume_metrics_path}")
        cand_sa = os.path.join(args.resume_from_dir, "self_anchor_probe.jsonl")
        if os.path.isfile(cand_sa):
            resume_sa_path = cand_sa
        start_stage = args.resume_stage + 1

    use_equal_kl_stage = args.mode == "anchored" and args.stage_alpha_mode == "equal_kl"
    use_cosine_decay_stage = args.mode == "anchored" and args.stage_alpha_mode == "cosine_decay"
    use_thermo_equal_kl_stage = args.mode == "anchored" and args.stage_alpha_mode == "thermo_equal_kl"
    use_uniform_eta_stage = args.mode == "anchored" and args.stage_alpha_mode == "uniform_eta"
    use_tmsc_stage = args.mode == "anchored" and args.stage_alpha_mode == "tmsc"
    use_sa_reg = args.self_anchor_reg_weight > 0.0
    if args.self_anchor_reg_weight < 0.0:
        raise ValueError(f"--self_anchor_reg_weight must be >= 0 (got {args.self_anchor_reg_weight}).")
    if use_sa_reg and args.self_anchor_reg_samples <= 0:
        raise ValueError(f"--self_anchor_reg_samples must be > 0 when --self_anchor_reg_weight > 0.")
    if use_sa_reg and args.self_anchor_reg_batch_size <= 0:
        raise ValueError(f"--self_anchor_reg_batch_size must be > 0 when --self_anchor_reg_weight > 0.")
    if not (0.0 < args.stage_step_scale_min <= 1.0):
        raise ValueError(
            f"--stage_step_scale_min must be in (0, 1] (got {args.stage_step_scale_min}; use 1.0 to disable)."
        )
    use_dynamic_stage = (
        use_equal_kl_stage
        or use_cosine_decay_stage
        or use_thermo_equal_kl_stage
        or use_uniform_eta_stage
        or use_tmsc_stage
    )
    if args.stage_alpha_mode != "fixed" and args.mode != "anchored":
        accelerator.print(
            f"[Warning] stage_alpha_mode='{args.stage_alpha_mode}' is only active in mode='anchored' (got mode='{args.mode}'); "
            f"falling back to fixed stage_alpha={stage_alpha:.4f}."
        )
    if use_tmsc_stage:
        if args.token_alpha_mode != "fixed":
            raise ValueError(
                "stage_alpha_mode='tmsc' requires token_alpha_mode='fixed' so cur_stage_alpha is not ignored."
            )
        if args.self_anchor_samples <= 0:
            raise ValueError(f"--self_anchor_samples must be > 0 (got {args.self_anchor_samples}).")
        if not (0.0 <= args.self_anchor_trim_ratio < 1.0):
            raise ValueError(f"--self_anchor_trim_ratio must be in [0, 1) (got {args.self_anchor_trim_ratio}).")
        if not (0.0 <= args.tmsc_ema_rho <= 1.0):
            raise ValueError(f"--tmsc_ema_rho must be in [0, 1] (got {args.tmsc_ema_rho}).")
        if not (0.0 < args.tmsc_alpha_min <= args.tmsc_alpha_max <= 1.0):
            raise ValueError(
                f"--tmsc_alpha_min/--tmsc_alpha_max must satisfy 0 < min <= max <= 1 "
                f"(got min={args.tmsc_alpha_min}, max={args.tmsc_alpha_max})."
            )
        if args.tmsc_debt_cap < 1.0:
            raise ValueError(f"--tmsc_debt_cap must be >= 1.0 (got {args.tmsc_debt_cap}).")
        if not (0.0 < args.stage_lr_scale_min <= 1.0):
            raise ValueError(
                f"--stage_lr_scale_min must be in (0, 1] (got {args.stage_lr_scale_min}; use 1.0 to disable stage LR scaling)."
            )
    if use_dynamic_stage and args.token_alpha_mode != "fixed":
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
    elif use_thermo_equal_kl_stage:
        extra_tag += f"+thermo_equal_kl_eta{args.thermo_target_eta:g}"
    elif use_uniform_eta_stage:
        extra_tag += f"+uniform_eta{args.thermo_target_eta:g}"
    if args.token_alpha_mode in ("jsd_gate", "entropy_gain"):
        extra_tag += f"+{args.token_alpha_mode}_t{args.token_alpha_tau:g}"
    elif args.token_alpha_mode in ("kl_trust", "trust_excess"):
        extra_tag += f"+{args.token_alpha_mode}_d{args.token_kl_delta:g}"
    elif args.token_alpha_mode == "excess_prob":
        extra_tag += "+excess_prob"
    if args.attn_lr_ratio != 1.0:
        extra_tag += f"+attnlr{args.attn_lr_ratio:g}"
    if use_tmsc_stage and args.tmsc_pacing_mode != "linear":
        extra_tag += f"+{args.tmsc_pacing_mode}"
    if args.stage_step_scale_min < 1.0:
        extra_tag += f"+smin{args.stage_step_scale_min:g}"
    if use_sa_reg:
        extra_tag += f"+sareg{args.self_anchor_reg_weight:g}"
    if args.init_from_teacher:
        extra_tag += "+init_sft"
    if args.l2_sp_weight > 0.0:
        extra_tag += f"+l2sp{args.l2_sp_weight:g}"
    if args.online_kd_mode == "taid":
        extra_tag += f"+taid_{args.taid_t_start:g}to{args.taid_t_end:g}"
    elif args.online_kd_mode == "amid":
        extra_tag += f"+amid_a{args.amid_alpha:g}_{args.taid_t_start:g}to{args.taid_t_end:g}"
    if args.resume_from_dir is not None:
        extra_tag += f"+res_s{args.resume_stage}"
    if use_tmsc_stage:
        run_name = f"{args.exp_name}+{args.mode}+T{eff_stages}xK{eff_epochs}+tmsc_sa{args.self_anchor_samples}{extra_tag}+{run_ts}"
    elif use_dynamic_stage:
        run_name = f"{args.exp_name}+{args.mode}+T{eff_stages}xK{eff_epochs}{extra_tag}+{run_ts}"
    else:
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
            f"lr_scale_min={args.stage_lr_scale_min:g} | step_scale_min={args.stage_step_scale_min:g} | "
            f"sa_reg={args.self_anchor_reg_weight:g} | group_by_length={args.group_by_length}"
        )
    accelerator.wait_for_everyone()

    # 1. Tokenizer & pre-tokenized datasets
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    collator = DynamicPaddingCollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)

    accelerator.print(f"[Data] Pre-tokenizing target dataset: {args.data_path}")
    train_dataset = PreTokenizedChatDataset(args.data_path, tokenizer=tokenizer, max_length=args.max_length)
    domain_probe_ds = build_stratified_domain_probe(
        train_dataset,
        num_samples=args.domain_probe_samples,
        seed=args.seed,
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

    # 3a. Startup self-anchor synthesis (zero external general data; used by TMSC probe and/or self-anchor reg)
    self_anchor_loader: DataLoader | None = None
    sa_reg_records: list[dict[str, list[int]]] = []
    tmsc_base_cache: dict[str, Any] | None = None
    tmsc_mu_bar: float = 0.0
    tmsc_tau_dom: float = 0.5
    tmsc_prev_sa_kl: float = 0.0
    tmsc_prev_dom_base_div: float = 0.0
    tmsc_delta_eta0: float | None = None
    tmsc_step_div0: float | None = None
    need_self_anchor = use_tmsc_stage or use_sa_reg
    raw_self_anchor_samples: list[dict[str, Any]] = []
    if need_self_anchor and resume_sa_path is None:
        keep_frac = max(1.0 - float(args.self_anchor_trim_ratio), 0.1)
        need_kept = (args.self_anchor_samples if use_tmsc_stage else 0) + (args.self_anchor_reg_samples if use_sa_reg else 0)
        target_raw_sa = max(int(math.ceil(need_kept / keep_frac)), need_kept)
        top_k_sa = max(512, int(math.ceil(target_raw_sa * 1.5)))
        accelerator.print(
            f"[Self-Anchor Startup] Synthesizing {target_raw_sa} raw self-anchor dialogues from p_base "
            f"(rank-sharded across {accelerator.num_processes} GPU(s), trim_ratio={args.self_anchor_trim_ratio:.2f}, "
            f"probe={args.self_anchor_samples if use_tmsc_stage else 0}, reg={args.self_anchor_reg_samples if use_sa_reg else 0})..."
        )
        raw_self_anchor_samples = synthesize_base_self_anchor_probe(
            base_model=ref_model,
            tokenizer=tokenizer,
            device=device,
            target_raw_samples=target_raw_sa,
            top_k_starters=top_k_sa,
            max_length=args.max_length,
            seed=args.seed,
            rank=accelerator.process_index,
            world_size=accelerator.num_processes,
        )
        accelerator.wait_for_everyone()
        if not raw_self_anchor_samples:
            raise RuntimeError(
                "Self-anchor synthesis produced no valid samples; "
                "refusing to continue."
            )

    # 3. Pre-training baseline probe (Base & SFT endpoints on domain + general + TMSC Stage-0 calibration)
    sa_valid_flag = 1
    if accelerator.is_main_process:
        baseline_record: dict[str, Any] = {"stage": -1, "label": "endpoints_baseline"}
        base_dom = evaluate_domain_probe(
            student_model=ref_model,
            ref_model=ref_model,
            sft_model=sft_model,
            probe_loader=domain_probe_loader,
            device=device,
            alpha=stage_alpha,
            beta=args.beta,
            temperature=args.temperature,
            interp_space=args.interp_space,
            logit_chunk_size=args.logit_chunk_size,
        )
        baseline_record["base_D0_kl_to_sft"] = base_dom["domain_D_kl_p_to_sft"]
        baseline_record["base_domain_nll"] = base_dom["domain_nll"]

        if need_self_anchor:
            kept_probe_samples: list[dict[str, Any]] = []
            kept_reg_samples: list[dict[str, Any]] = []
            sa_filter_info: dict[str, Any] = {}
            if resume_sa_path is not None:
                accelerator.print(f"[Self-Anchor Resume] Loading locked probe/reg splits from {resume_sa_path}")
                with open(resume_sa_path, "r", encoding="utf-8") as rsf:
                    raw_lines = rsf.readlines()
                for line in raw_lines:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if not rec.get("kept", False):
                        continue
                    msgs = rec.get("messages", [])
                    if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                        continue
                    tok = tokenize_messages(msgs, tokenizer=tokenizer, max_length=args.max_length)
                    n_valid_tok = sum(lbl != -100 for lbl in tok["labels"][1:])
                    if n_valid_tok <= 0:
                        continue
                    item = {
                        "input_ids": tok["input_ids"],
                        "labels": tok["labels"],
                        "messages": msgs,
                        "starter_token_id": rec.get("starter_token_id"),
                        "valid_tokens": int(n_valid_tok),
                        "sft_kl_base_to_sft": float(rec.get("sft_kl_base_to_sft", 0.0)),
                    }
                    split_name = rec.get("split", "probe")
                    if split_name == "probe":
                        kept_probe_samples.append(item)
                    elif split_name == "reg":
                        kept_reg_samples.append(item)
                if (use_tmsc_stage and not kept_probe_samples) or (use_sa_reg and not kept_reg_samples):
                    sa_valid_flag = 0
                else:
                    sa_dump_path = os.path.join(run_dir, "self_anchor_probe.jsonl")
                    with open(sa_dump_path, "w", encoding="utf-8") as saf:
                        saf.writelines(raw_lines)
                    sa_filter_info = {
                        "sft_self_anchor_kl": 0.0,
                        "self_anchor_kept_seqs": len(kept_probe_samples),
                        "self_anchor_tokens": sum(int(r["valid_tokens"]) for r in kept_probe_samples),
                        "self_anchor_trim_cutoff_kl": 0.0,
                    }
            else:
                kept_sa_samples, sa_filter_info = filter_ood_self_anchor_samples(
                    base_model=ref_model,
                    sft_model=sft_model,
                    raw_samples=raw_self_anchor_samples,
                    collator=collator,
                    device=device,
                    trim_ratio=args.self_anchor_trim_ratio,
                    batch_size=args.probe_batch_size,
                    temperature=args.temperature,
                    logit_chunk_size=args.logit_chunk_size,
                )
                if not kept_sa_samples or sa_filter_info["self_anchor_tokens"] <= 0:
                    sa_valid_flag = 0
                else:
                    # Stratified disjoint split into held-out TMSC probe vs training self-anchor reg set
                    total_kept = len(kept_sa_samples)
                    if use_tmsc_stage and use_sa_reg:
                        n_probe = min(args.self_anchor_samples, max(1, total_kept // 2))
                        if n_probe >= total_kept:
                            probe_idx_set = set(range(total_kept))
                        elif n_probe == 1:
                            probe_idx_set = {total_kept // 2}
                        else:
                            probe_idx_set = {
                                int(round(i * (total_kept - 1) / (n_probe - 1))) for i in range(n_probe)
                            }
                        kept_probe_samples = [kept_sa_samples[i] for i in range(total_kept) if i in probe_idx_set]
                        kept_reg_samples = [kept_sa_samples[i] for i in range(total_kept) if i not in probe_idx_set]
                        if not kept_reg_samples:
                            sa_valid_flag = 0
                    elif use_tmsc_stage:
                        kept_probe_samples = kept_sa_samples
                        kept_reg_samples = []
                    else:
                        kept_probe_samples = []
                        kept_reg_samples = kept_sa_samples

                if sa_valid_flag == 1:
                    probe_keys = {
                        (s.get("starter_token_id"), len(s["input_ids"]), s["messages"][0]["content"])
                        for s in kept_probe_samples
                    }
                    reg_keys = {
                        (s.get("starter_token_id"), len(s["input_ids"]), s["messages"][0]["content"])
                        for s in kept_reg_samples
                    }
                    sa_dump_path = os.path.join(run_dir, "self_anchor_probe.jsonl")
                    with open(sa_dump_path, "w", encoding="utf-8") as saf:
                        for split_name, split_list in (("probe", kept_probe_samples), ("reg", kept_reg_samples)):
                            for rec in split_list:
                                saf.write(
                                    json.dumps(
                                        {
                                            "kept": True,
                                            "split": split_name,
                                            "starter_token_id": rec.get("starter_token_id"),
                                            "valid_tokens": rec.get("valid_tokens"),
                                            "sft_kl_base_to_sft": rec.get("sft_kl_base_to_sft"),
                                            "messages": rec.get("messages", []),
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                        for rec in raw_self_anchor_samples:
                            key = (rec.get("starter_token_id"), len(rec["input_ids"]), rec["messages"][0]["content"])
                            if key not in probe_keys and key not in reg_keys:
                                saf.write(
                                    json.dumps(
                                        {
                                            "kept": False,
                                            "split": "dropped",
                                            "starter_token_id": rec.get("starter_token_id"),
                                            "messages": rec.get("messages", []),
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )

            if sa_valid_flag == 1:
                if use_sa_reg:
                    sa_reg_records = [
                        {"input_ids": r["input_ids"], "labels": r["labels"]} for r in kept_reg_samples
                    ]
                    baseline_record["self_anchor_reg_seqs"] = len(sa_reg_records)
                    baseline_record["self_anchor_reg_tokens"] = int(
                        sum(int(r.get("valid_tokens", 0)) for r in kept_reg_samples)
                    )

                if use_tmsc_stage:
                    # Recompute exact token-weighted sft_self_anchor_kl strictly on the held-out probe split
                    probe_toks = sum(int(r.get("valid_tokens", 0)) for r in kept_probe_samples)
                    probe_kl_sum = sum(
                        int(r.get("valid_tokens", 0)) * float(r.get("sft_kl_base_to_sft", 0.0))
                        for r in kept_probe_samples
                    )
                    probe_sft_sa_kl = probe_kl_sum / max(probe_toks, 1)
                    sa_filter_info["sft_self_anchor_kl"] = float(probe_sft_sa_kl)
                    sa_filter_info["self_anchor_kept_seqs"] = len(kept_probe_samples)
                    sa_filter_info["self_anchor_tokens"] = int(probe_toks)

                    self_anchor_ds = ListTokenDataset(kept_probe_samples)
                    self_anchor_loader = DataLoader(
                        self_anchor_ds, batch_size=args.probe_batch_size, shuffle=False, collate_fn=collator
                    )
                    tmsc_calib, tmsc_base_cache = calibrate_tmsc_stage0(
                        base_model=ref_model,
                        sft_model=sft_model,
                        domain_probe_loader=domain_probe_loader,
                        device=device,
                        sft_self_anchor_kl=sa_filter_info["sft_self_anchor_kl"],
                        beta=args.beta,
                        temperature=args.temperature,
                        logit_chunk_size=args.logit_chunk_size,
                    )
                    tmsc_mu_bar = float(tmsc_calib["mu_0"])
                    tmsc_tau_dom = float(tmsc_calib["tau_dom"])
                    tmsc_prev_sa_kl = 0.0
                    tmsc_prev_dom_base_div = 0.0
                    tmsc_delta_eta0 = None
                    tmsc_step_div0 = None
                    baseline_record.update(sa_filter_info)
                    baseline_record.update({f"tmsc_{k}": v for k, v in tmsc_calib.items()})
                    accelerator.print(
                        f"[TMSC Stage-0 Calibration] probe_kept={sa_filter_info['self_anchor_kept_seqs']} "
                        f"(tokens={sa_filter_info['self_anchor_tokens']}) | reg_kept={len(sa_reg_records)} | "
                        f"sft_sa_kl={sa_filter_info['sft_self_anchor_kl']:.6f} | "
                        f"d_dom_sft={tmsc_calib['d_dom_sft_beta']:.6f} | "
                        f"tau_dom={tmsc_tau_dom:.4f} | mu_0={tmsc_mu_bar:.6f}"
                    )

        if sa_valid_flag == 1:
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
    del raw_self_anchor_samples
    if need_self_anchor:
        if accelerator.num_processes > 1:
            sa_flag_buf = torch.tensor([sa_valid_flag], device=device, dtype=torch.int64)
            dist.broadcast(sa_flag_buf, src=0)
            sa_valid_flag = int(sa_flag_buf[0].item())
        if sa_valid_flag == 0:
            raise RuntimeError(
                "Self-anchor synthesis produced no valid samples; "
                "refusing to continue."
            )
        if use_sa_reg and accelerator.num_processes > 1:
            reg_obj = [sa_reg_records if accelerator.is_main_process else None]
            dist.broadcast_object_list(reg_obj, src=0)
            sa_reg_records = reg_obj[0] or []
    sa_reg_dataset = ListTokenDataset(sa_reg_records) if (use_sa_reg and sa_reg_records) else None
    accelerator.wait_for_everyone()

    # 3b. Stage-0 one-time calibration for Closed-Loop Thermodynamic Equal-KL (`thermo_equal_kl`)
    thermo_tau_cap: float = 1.0
    thermo_d_target: float = 0.0
    thermo_base_arc_step: float | None = None
    if use_thermo_equal_kl_stage:
        if accelerator.is_main_process:
            cal_info = calibrate_thermo_equal_kl(
                ref_model=ref_model,
                sft_model=sft_model,
                probe_loader=domain_probe_loader,
                device=device,
                target_eta=args.thermo_target_eta,
                tail_quantile=args.thermo_tail_quantile,
                temperature=args.temperature,
                interp_space=args.interp_space,
                logit_chunk_size=args.logit_chunk_size,
            )
            thermo_tau_cap = float(cal_info["tau_cap"])
            thermo_d_target = float(cal_info["d_target"])
            cal_record = {"stage": -1, "label": "thermo_equal_kl_calibration", **cal_info}
            with open(metrics_file, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(cal_record) + "\n")
            accelerator.print(
                f"[Thermo Equal-KL Calibration] target_eta={cal_info['target_eta']:.4f} | "
                f"Q{cal_info['tail_quantile']:.2f} tau_cap={thermo_tau_cap:.6f} | "
                f"D_init={cal_info['d_init']:.6f} | D_target={thermo_d_target:.6f} | "
                f"probe_tokens={cal_info['probe_tokens']}"
            )
        if accelerator.num_processes > 1:
            cal_buf = torch.tensor([thermo_tau_cap, thermo_d_target], device=device, dtype=torch.float64)
            dist.broadcast(cal_buf, src=0)
            thermo_tau_cap = float(cal_buf[0].item())
            thermo_d_target = float(cal_buf[1].item())
        accelerator.wait_for_everyone()

    # 4. Outer continuation stage loop
    active_stage_kl_delta: float | None = args.stage_kl_delta if args.stage_kl_delta > 0.0 else None
    one_minus_cum_eta = 1.0
    stage_alpha_history: list[float] = []

    if args.resume_from_dir is not None and resume_ckpt_dir is not None and resume_metrics_path is not None:
        prev_stage_recs: list[dict[str, Any]] = []
        with open(resume_metrics_path, "r", encoding="utf-8") as rmf:
            for line in rmf:
                if not line.strip():
                    continue
                rec = json.loads(line)
                st = rec.get("stage", -1)
                if isinstance(st, int) and 0 <= st <= args.resume_stage and "stage_alpha" in rec:
                    prev_stage_recs.append(rec)
        prev_stage_recs.sort(key=lambda r: r["stage"])
        last_rec = next((r for r in reversed(prev_stage_recs) if r["stage"] == args.resume_stage), None)
        if last_rec is None:
            raise ValueError(f"Could not find stage={args.resume_stage} diagnostics in {resume_metrics_path}")
        stage_alpha_history = [float(r["stage_alpha"]) for r in prev_stage_recs]
        one_minus_cum_eta = max(1.0 - float(last_rec["cum_eta"]), 1e-6)
        if use_tmsc_stage:
            tmsc_mu_bar = float(last_rec.get("tmsc_mu_bar", tmsc_mu_bar))
            tmsc_prev_sa_kl = float(last_rec.get("self_anchor_kl_base_to_p", 0.0))
            tmsc_prev_dom_base_div = float(last_rec.get("domain_div_from_base_beta", 0.0))
            if last_rec.get("tmsc_delta_eta0"):
                tmsc_delta_eta0 = float(last_rec["tmsc_delta_eta0"])
            if last_rec.get("tmsc_step_div0"):
                tmsc_step_div0 = float(last_rec["tmsc_step_div0"])

        resume_model = load_causal_lm(resume_ckpt_dir, dtype=student_dtype, attn_impl=args.attn_implementation)
        current_student_cpu_state = {
            k: v.detach().cpu().to(student_dtype).clone() for k, v in resume_model.state_dict().items()
        }
        del resume_model
        gc.collect()
        _malloc_trim()
        ref_model.load_state_dict(current_student_cpu_state, strict=True)

        if accelerator.is_main_process:
            resume_meta = {
                "stage": args.resume_stage,
                "label": "resume_state",
                "resume_from_dir": args.resume_from_dir,
                "resume_ckpt_dir": resume_ckpt_dir,
                "cum_eta": 1.0 - one_minus_cum_eta,
                "tmsc_mu_bar": tmsc_mu_bar,
                "tmsc_prev_sa_kl": tmsc_prev_sa_kl,
                "tmsc_prev_dom_base_div": tmsc_prev_dom_base_div,
                "tmsc_delta_eta0": tmsc_delta_eta0,
                "tmsc_step_div0": tmsc_step_div0,
            }
            with open(metrics_file, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(resume_meta) + "\n")
            accelerator.print(
                f"[Resume] Loaded stage_{args.resume_stage} from {resume_ckpt_dir} -> continuing stages {start_stage}..{eff_stages - 1} | "
                f"cum_eta={1.0 - one_minus_cum_eta:.4f} | mu_bar={tmsc_mu_bar:.6f} | "
                f"prev_sa_kl={tmsc_prev_sa_kl:.6f} | prev_dom_base_div={tmsc_prev_dom_base_div:.4f}"
            )
        accelerator.wait_for_everyone()

    for stage_t in range(start_stage, eff_stages):
        stage_alpha_info: dict[str, Any] | None = None
        stage_lr_mult = 1.0
        stage_step_scale = 1.0
        early_stop_stage = False

        # Ensure ref_model & sft_model are on GPU for stage-alpha solvers (student not loaded yet -> 30.6G for 8B)
        if args.offload_frozen_to_cpu:
            ref_model.to(device)
            sft_model.to(device)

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
        elif use_thermo_equal_kl_stage:
            if accelerator.is_main_process:
                stage_alpha_info = solve_stage_alpha_thermo_equal_kl(
                    ref_model=ref_model,
                    sft_model=sft_model,
                    probe_loader=domain_probe_loader,
                    device=device,
                    remaining_stages=eff_stages - stage_t,
                    tau_cap=thermo_tau_cap,
                    d_target=thermo_d_target,
                    base_arc_step=thermo_base_arc_step,
                    debt_cap=args.thermo_debt_cap,
                    alpha_min=args.stage_alpha_min,
                    alpha_max=args.stage_alpha_max,
                    grid_size=args.stage_alpha_grid_size,
                    beta=args.beta,
                    temperature=args.temperature,
                    interp_space=args.interp_space,
                    logit_chunk_size=args.logit_chunk_size,
                )
                early_stop_stage = bool(stage_alpha_info["early_stop"])
                cur_stage_alpha = float(stage_alpha_info["alpha"])
                if not early_stop_stage:
                    thermo_base_arc_step = float(stage_alpha_info["base_arc_step"])
                    if thermo_base_arc_step > 0.0 and args.stage_lr_scale_min < 1.0:
                        raw_mult = float(stage_alpha_info["arc_step_achieved"]) / thermo_base_arc_step
                        stage_lr_mult = min(1.0, max(float(args.stage_lr_scale_min), raw_mult))
            else:
                cur_stage_alpha = 0.0
                thermo_base_arc_step = float(thermo_base_arc_step or 0.0)
            if accelerator.num_processes > 1:
                sync_buf = torch.tensor(
                    [
                        cur_stage_alpha,
                        float(thermo_base_arc_step or 0.0),
                        stage_lr_mult,
                        1.0 if early_stop_stage else 0.0,
                    ],
                    device=device,
                    dtype=torch.float64,
                )
                dist.broadcast(sync_buf, src=0)
                cur_stage_alpha = float(sync_buf[0].item())
                thermo_base_arc_step = float(sync_buf[1].item()) if sync_buf[1].item() > 0.0 else None
                stage_lr_mult = float(sync_buf[2].item())
                early_stop_stage = bool(sync_buf[3].item() > 0.5)
        elif use_tmsc_stage:
            tmsc_alpha_eq = 0.0
            tmsc_max_surplus = 0.0
            if accelerator.is_main_process:
                stage_alpha_info = solve_stage_alpha_tmsc(
                    ref_model=ref_model,
                    sft_model=sft_model,
                    probe_loader=domain_probe_loader,
                    device=device,
                    remaining_stages=eff_stages - stage_t,
                    mu_bar=tmsc_mu_bar,
                    tau_dom=tmsc_tau_dom,
                    base_probe_cache=tmsc_base_cache,
                    one_minus_cum_eta=one_minus_cum_eta,
                    delta_eta0=tmsc_delta_eta0,
                    base_step_div0=tmsc_step_div0,
                    alpha_min=args.tmsc_alpha_min,
                    alpha_max=args.tmsc_alpha_max,
                    grid_size=max(args.stage_alpha_grid_size, 32),
                    beta=args.beta,
                    temperature=args.temperature,
                    interp_space=args.interp_space,
                    logit_chunk_size=args.logit_chunk_size,
                    surplus_eps=args.tmsc_surplus_eps,
                    debt_cap=args.tmsc_debt_cap,
                    lr_scale_min=args.stage_lr_scale_min,
                    step_scale_min=args.stage_step_scale_min,
                    pacing_mode=args.tmsc_pacing_mode,
                )
                early_stop_stage = bool(stage_alpha_info["should_stop"])
                cur_stage_alpha = float(stage_alpha_info["alpha"])
                stage_lr_mult = float(stage_alpha_info["lr_scale"])
                stage_step_scale = float(stage_alpha_info["step_scale"])
                if float(stage_alpha_info["delta_eta0"]) > 0.0:
                    tmsc_delta_eta0 = float(stage_alpha_info["delta_eta0"])
                if float(stage_alpha_info["step_div0"]) > 0.0:
                    tmsc_step_div0 = float(stage_alpha_info["step_div0"])
                tmsc_alpha_eq = float(stage_alpha_info["alpha_eq"])
                tmsc_max_surplus = float(stage_alpha_info["max_surplus"])
            else:
                cur_stage_alpha = 0.0
                stage_lr_mult = 1.0
                stage_step_scale = 1.0
            if accelerator.num_processes > 1:
                sync_buf = torch.tensor(
                    [
                        1.0 if early_stop_stage else 0.0,
                        cur_stage_alpha,
                        stage_lr_mult,
                        stage_step_scale,
                        float(tmsc_delta_eta0 or 0.0),
                        float(tmsc_step_div0 or 0.0),
                        tmsc_alpha_eq,
                        tmsc_max_surplus,
                    ],
                    device=device,
                    dtype=torch.float64,
                )
                dist.broadcast(sync_buf, src=0)
                early_stop_stage = bool(sync_buf[0].item() > 0.5)
                cur_stage_alpha = float(sync_buf[1].item())
                stage_lr_mult = float(sync_buf[2].item())
                stage_step_scale = float(sync_buf[3].item())
                tmsc_delta_eta0 = float(sync_buf[4].item()) if sync_buf[4].item() > 0.0 else None
                tmsc_step_div0 = float(sync_buf[5].item()) if sync_buf[5].item() > 0.0 else None
                tmsc_alpha_eq = float(sync_buf[6].item())
                tmsc_max_surplus = float(sync_buf[7].item())
        elif use_uniform_eta_stage:
            eta_star = min(max(float(args.thermo_target_eta), 1e-4), 1.0 - 1e-4)
            delta_eta = eta_star / float(max(eff_stages, 1))
            cur_stage_alpha = float(delta_eta / max(1.0 - stage_t * delta_eta, 1e-6))
            cur_stage_alpha = min(max(cur_stage_alpha, float(args.stage_alpha_min)), float(args.stage_alpha_max))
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

        if early_stop_stage:
            if use_tmsc_stage:
                accelerator.print(
                    f"\n[TMSC Early Stop] Stage {stage_t}: Pareto equilibrium reached "
                    f"(max_surplus={tmsc_max_surplus:.6f} <= eps={args.tmsc_surplus_eps:.6f}, "
                    f"alpha_eq={tmsc_alpha_eq:.4f}, mu_bar={tmsc_mu_bar:.6f}). Stopping continuation cleanly."
                )
            else:
                accelerator.print(
                    f"\n[Early Completion] Stage {stage_t}: current damped distance "
                    f"D_t(0)={stage_alpha_info['d_current'] if stage_alpha_info else 0.0:.6f} <= "
                    f"D_target={thermo_d_target:.6f}. Stopping continuation early."
                )
            if accelerator.is_main_process:
                if use_tmsc_stage:
                    early_stop_record = {
                        "stage": stage_t,
                        "label": "tmsc_early_stop",
                        "tmsc_alpha_eq": tmsc_alpha_eq,
                        "tmsc_max_surplus": tmsc_max_surplus,
                        "tmsc_mu_bar": tmsc_mu_bar,
                        "final_cum_eta": 1.0 - one_minus_cum_eta,
                    }
                    with open(metrics_file, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps(early_stop_record) + "\n")
                final_dir = os.path.join(run_dir, "final_model")
                save_model = load_causal_lm(args.student_model_path, dtype=student_dtype, attn_impl=args.attn_implementation)
                if current_student_cpu_state is not None:
                    save_model.load_state_dict(current_student_cpu_state, strict=True)
                save_checkpoint_with_dtype(save_model, tokenizer, final_dir, save_dtype, student_dtype)
                del save_model
                alpha_summary = ", ".join(f"Stage {i}={a:.4f}" for i, a in enumerate(stage_alpha_history))
                accelerator.print(f"[Summary] Per-stage alpha schedule (early stop): {alpha_summary} | final_cum_eta={1.0 - one_minus_cum_eta:.4f}")
                accelerator.print(f"[Done] Saved final model to {final_dir}")
            accelerator.wait_for_everyone()
            break

        stage_alpha_history.append(cur_stage_alpha)
        if args.mode == "anchored":
            one_minus_cum_eta *= (1.0 - cur_stage_alpha)
            cur_cum_eta = 1.0 - one_minus_cum_eta
        else:
            cur_cum_eta = cur_stage_alpha

        stage_lr = args.learning_rate * stage_lr_mult
        accelerator.print(
            f"\n{'=' * 72}\n"
            f"Stage {stage_t + 1}/{eff_stages} | mode={args.mode} | stage_alpha_mode={args.stage_alpha_mode} | "
            f"alpha_t={cur_stage_alpha:.4f} | cum_eta={cur_cum_eta:.4f} | peak_lr={stage_lr:.2e}\n"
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
        elif use_thermo_equal_kl_stage and accelerator.is_main_process and stage_alpha_info is not None:
            accelerator.print(
                f"[Stage {stage_t} Thermo Equal-KL Solver] alpha_t={cur_stage_alpha:.4f} (raw={stage_alpha_info['raw_alpha']:.4f}) | "
                f"a_end={stage_alpha_info['a_end']:.4f} | D_cur={stage_alpha_info['d_current']:.6f} -> D_tgt={stage_alpha_info['d_target']:.6f} | "
                f"L_rem={stage_alpha_info['arc_rem']:.4f} | dL_tgt={stage_alpha_info['arc_step_target']:.4f} "
                f"(dL_0={stage_alpha_info['base_arc_step']:.4f}, debt_cap={stage_alpha_info['debt_capped']}) | "
                f"lr_mult={stage_lr_mult:.3f} | clamped={stage_alpha_info['clamped']} | probe_tokens={stage_alpha_info['probe_tokens']}"
            )
        elif use_tmsc_stage and accelerator.is_main_process and stage_alpha_info is not None:
            accelerator.print(
                f"[Stage {stage_t} TMSC Solver] mode={args.tmsc_pacing_mode} | "
                f"alpha_t={cur_stage_alpha:.4f} (raw={stage_alpha_info['raw_alpha']:.4f}) | "
                f"alpha_eq={stage_alpha_info['alpha_eq']:.4f} (peak={stage_alpha_info['alpha_eq_peak']:.4f}) | "
                f"max_surplus={stage_alpha_info['max_surplus']:.6f} | "
                f"mu_bar={tmsc_mu_bar:.6f} | d_pt_0={stage_alpha_info['d_pt_0']:.4f} | "
                f"d_eta={stage_alpha_info['achieved_delta_eta']:.4f} (d_eta0={stage_alpha_info['delta_eta0']:.4f}, debt_cap={stage_alpha_info['debt_capped']}) | "
                f"step_div={stage_alpha_info['achieved_div']:.4f} (div0={stage_alpha_info['step_div0']:.4f}) | "
                f"lr_scale={stage_lr_mult:.3f} | step_scale={stage_step_scale:.3f} | "
                f"clamped={stage_alpha_info['clamped']} | probe_tokens={stage_alpha_info['probe_tokens']}"
            )

        # Build fresh student model in student_dtype (default fp32 master weights) initialized from previous stage
        init_model_path = args.teacher_model_path if (stage_t == 0 and args.init_from_teacher) else args.student_model_path
        student_model = load_causal_lm(init_model_path, dtype=student_dtype, attn_impl=args.attn_implementation)
        if stage_t > 0 and current_student_cpu_state is not None:
            student_model.load_state_dict(current_student_cpu_state, strict=True)
            current_student_cpu_state = None
            gc.collect()
            _malloc_trim()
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
            num_workers=0,
            pin_memory=True,
        )

        use_ds_cpu_adam = (
            accelerator.state.deepspeed_plugin is not None
            and accelerator.state.deepspeed_plugin.deepspeed_config.get("zero_optimization", {})
            .get("offload_optimizer", {})
            .get("device")
            == "cpu"
        )
        # Temporarily offload frozen ref/sft models to CPU during DeepSpeed/DDP init so
        # Stage1And2ZeroOptimizer's temporary flattened_buffer allocation has full GPU headroom.
        # On single-GPU non-DeepSpeed runs without --offload_frozen_to_cpu, keep them on GPU to
        # avoid a +2x model-size CPU RAM spike (critical under container cgroup memory caps).
        if (
            accelerator.state.deepspeed_plugin is not None
            or accelerator.num_processes > 1
            or args.offload_frozen_to_cpu
        ):
            ref_model.to("cpu")
            sft_model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        split_offload_opt: SplitOffloadAdamW8bit | None = None
        if args.cpu_offload_optimizer:
            student_wrapper.to(device)
            split_offload_opt = SplitOffloadAdamW8bit(
                list(student_wrapper.parameters()), lr=stage_lr, weight_decay=args.weight_decay
            )
            optimizer = split_offload_opt.opt_a
            if accelerator.num_processes > 1:
                student_wrapper = accelerator.prepare(student_wrapper)
        else:
            optimizer = build_optimizer(
                student_wrapper,
                lr=stage_lr,
                weight_decay=args.weight_decay,
                attn_lr_ratio=args.attn_lr_ratio,
                use_8bit_adam=args.use_8bit_adam,
                use_ds_cpu_adam=use_ds_cpu_adam,
            )
            # Prepare student_wrapper + optimizer first, then attach lr_scheduler to the underlying optimizer
            # and step it explicitly on sync_gradients (works for both plain DDP and DeepSpeed without double-stepping).
            student_wrapper, optimizer = accelerator.prepare(student_wrapper, optimizer)

        # In online KD modes (TAID/AMiD) without L2-SP or self-anchor regularization, ref_model is unused
        # during the training loop; keep it on CPU (~6.2 GiB VRAM saved per GPU) and move to GPU only for probes.
        keep_ref_on_cpu = (
            args.offload_frozen_to_cpu
            or (
                args.online_kd_mode != "none"
                and args.l2_sp_weight <= 0.0
                and not use_sa_reg
            )
        )
        if keep_ref_on_cpu:
            ref_model.to("cpu")
        else:
            ref_model.to(device)
        if args.offload_frozen_to_cpu:
            sft_model.to("cpu")
        else:
            sft_model.to(device)
        steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
        full_stage_opt_steps = max(steps_per_epoch * eff_epochs, 1)
        total_opt_steps = max(1, int(round(full_stage_opt_steps * stage_step_scale)))
        warmup_steps = int(total_opt_steps * args.warmup_ratio)
        if stage_step_scale < 1.0:
            accelerator.print(
                f"[Stage {stage_t} Step Budget] step_scale={stage_step_scale:.3f} -> "
                f"{total_opt_steps}/{full_stage_opt_steps} opt steps (~{total_opt_steps / max(steps_per_epoch, 1):.2f}/{eff_epochs} epochs)"
            )
        base_optimizer = optimizer
        while not isinstance(base_optimizer, torch.optim.Optimizer) and hasattr(base_optimizer, "optimizer"):
            base_optimizer = base_optimizer.optimizer
        lr_scheduler = get_cosine_schedule_with_warmup(
            base_optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
        )

        # Optional cyclic rank-sharded iterator for stage-local self-anchor tangent-space regularization
        is_deepspeed = accelerator.state.deepspeed_plugin is not None
        sa_iter = None
        if use_sa_reg and sa_reg_dataset is not None:
            sa_sampler = DistributedSampler(
                sa_reg_dataset,
                num_replicas=accelerator.num_processes,
                rank=accelerator.process_index,
                shuffle=True,
                seed=args.seed + stage_t * 1000 + 7,
                drop_last=False,
            )
            sa_reg_loader = DataLoader(
                sa_reg_dataset,
                batch_size=args.self_anchor_reg_batch_size,
                sampler=sa_sampler,
                collate_fn=collator,
                num_workers=0,
                pin_memory=True,
            )

            def _cycle_sa_loader(loader: DataLoader, smp: DistributedSampler):
                sa_ep = 0
                while True:
                    smp.set_epoch(sa_ep)
                    for b in loader:
                        yield b
                    sa_ep += 1

            sa_iter = _cycle_sa_loader(sa_reg_loader, sa_sampler)

        global_step = 0
        running_loss_sum = 0.0
        running_tokens = 0
        running_sa_loss_sum = 0.0
        running_sa_tokens = 0
        grad_accum = args.gradient_accumulation_steps

        use_student_as_ref = args.online_kd_mode != "none"
        eff_interp_space = (
            "logit" if args.online_kd_mode == "taid" else ("power" if args.online_kd_mode == "amid" else args.interp_space)
        )
        online_t = float(args.taid_t_start)
        taid_m = 0.0
        taid_prev_loss: float | None = None

        # Cache frozen lm_head weights once per stage when --offload_frozen_to_cpu is enabled
        stage_sft_w_cpu: torch.Tensor | None = None
        stage_sft_b_cpu: torch.Tensor | None = None
        stage_ref_w_cpu: torch.Tensor | None = None
        stage_ref_b_cpu: torch.Tensor | None = None
        if args.offload_frozen_to_cpu:
            _, sft_hd_s = unwrap_backbone_and_head(sft_model)
            stage_sft_w_cpu = sft_hd_s.weight.detach().cpu().clone()
            stage_sft_b_cpu = sft_hd_s.bias.detach().cpu().clone() if getattr(sft_hd_s, "bias", None) is not None else None
            _, ref_hd_s = unwrap_backbone_and_head(ref_model)
            stage_ref_w_cpu = ref_hd_s.weight.detach().cpu().clone()
            stage_ref_b_cpu = ref_hd_s.bias.detach().cpu().clone() if getattr(ref_hd_s, "bias", None) is not None else None

        for epoch in range(eff_epochs):
            if global_step >= total_opt_steps:
                break
            sampler.set_epoch(epoch)
            rem_opt = max(total_opt_steps - global_step, 1)
            epoch_pbar_total = min(len(train_loader), rem_opt * grad_accum)
            pbar = tqdm(
                total=epoch_pbar_total,
                desc=f"Stage {stage_t} Epoch {epoch + 1}/{eff_epochs}",
                disable=not accelerator.is_main_process,
            )
            loader_iter = iter(train_loader)
            prefetch_q: list[
                tuple[
                    list[dict[str, torch.Tensor]],
                    list[torch.Tensor] | None,
                    list[torch.Tensor] | None,
                    dict[str, torch.Tensor] | None,
                    torch.Tensor | None,
                ]
            ] = []
            loader_exhausted = False
            while global_step < total_opt_steps:
                eff_alpha_now = online_t if use_student_as_ref else cur_stage_alpha
                if args.offload_frozen_to_cpu:
                    if not prefetch_q:
                        if loader_exhausted:
                            break
                        n_pref = max(1, min(int(args.frozen_prefetch_windows), total_opt_steps - global_step))
                        raw_windows: list[list[dict[str, torch.Tensor]]] = []
                        raw_sa_batches: list[dict[str, torch.Tensor] | None] = []
                        for _ in range(n_pref):
                            w_cur: list[dict[str, torch.Tensor]] = []
                            for _ in range(grad_accum):
                                try:
                                    w_cur.append(next(loader_iter))
                                except StopIteration:
                                    loader_exhausted = True
                                    break
                            if not w_cur:
                                break
                            raw_windows.append(w_cur)
                            raw_sa_batches.append(next(sa_iter) if sa_iter is not None else None)
                            if loader_exhausted:
                                break
                        if not raw_windows:
                            break
                        need_sft_w = not (args.token_alpha_mode == "fixed" and eff_alpha_now <= 0.0)
                        need_ref_w = (not use_student_as_ref) and not (args.token_alpha_mode == "fixed" and eff_alpha_now >= 1.0)
                        all_sft_hs: list[list[torch.Tensor] | None] = [None] * len(raw_windows)
                        all_ref_hs: list[list[torch.Tensor] | None] = [None] * len(raw_windows)
                        all_sa_ref_h: list[torch.Tensor | None] = [None] * len(raw_windows)
                        if need_sft_w:
                            sft_model.to(device)
                            for wi, w_cur in enumerate(raw_windows):
                                hs_list: list[torch.Tensor] = []
                                for wb in w_cur:
                                    w_ids = wb["input_ids"].to(device, non_blocking=True)
                                    w_mask = wb["attention_mask"].to(device, non_blocking=True)
                                    w_vm = wb["labels"][:, 1:].to(device, non_blocking=True) != -100
                                    vh, _, _ = extract_frozen_hidden_states(sft_model, w_ids, w_mask, w_vm)
                                    hs_list.append(vh.detach().cpu())
                                    del w_ids, w_mask, w_vm, vh
                                all_sft_hs[wi] = hs_list
                            sft_model.to("cpu")
                            torch.cuda.empty_cache()
                        if need_ref_w or (sa_iter is not None):
                            ref_model.to(device)
                            for wi, (w_cur, sb_cur) in enumerate(zip(raw_windows, raw_sa_batches)):
                                if need_ref_w:
                                    hs_list = []
                                    for wb in w_cur:
                                        w_ids = wb["input_ids"].to(device, non_blocking=True)
                                        w_mask = wb["attention_mask"].to(device, non_blocking=True)
                                        w_vm = wb["labels"][:, 1:].to(device, non_blocking=True) != -100
                                        vh, _, _ = extract_frozen_hidden_states(ref_model, w_ids, w_mask, w_vm)
                                        hs_list.append(vh.detach().cpu())
                                        del w_ids, w_mask, w_vm, vh
                                    all_ref_hs[wi] = hs_list
                                if sb_cur is not None:
                                    sa_ids0 = sb_cur["input_ids"].to(device, non_blocking=True)
                                    sa_mask0 = sb_cur["attention_mask"].to(device, non_blocking=True)
                                    sa_vm0 = sb_cur["labels"][:, 1:].to(device, non_blocking=True) != -100
                                    vh_sa, _, _ = extract_frozen_hidden_states(ref_model, sa_ids0, sa_mask0, sa_vm0)
                                    all_sa_ref_h[wi] = vh_sa.detach().cpu()
                                    del sa_ids0, sa_mask0, sa_vm0, vh_sa
                            ref_model.to("cpu")
                            torch.cuda.empty_cache()
                        for wi in range(len(raw_windows)):
                            prefetch_q.append((raw_windows[wi], all_sft_hs[wi], all_ref_hs[wi], raw_sa_batches[wi], all_sa_ref_h[wi]))
                        del raw_windows, raw_sa_batches, all_sft_hs, all_ref_hs, all_sa_ref_h
                    window, pre_sft_hs, pre_ref_hs, pre_sa_batch, pre_sa_ref_h = prefetch_q.pop(0)
                    ref_w_gpu = stage_ref_w_cpu.to(device) if (stage_ref_w_cpu is not None and (pre_ref_hs is not None or pre_sa_ref_h is not None)) else None
                    ref_b_gpu = stage_ref_b_cpu.to(device) if (stage_ref_b_cpu is not None and ref_w_gpu is not None) else None
                    sft_w_gpu = stage_sft_w_cpu.to(device) if (stage_sft_w_cpu is not None and pre_sft_hs is not None) else None
                    sft_b_gpu = stage_sft_b_cpu.to(device) if (stage_sft_b_cpu is not None and sft_w_gpu is not None) else None
                else:
                    window = []
                    for _ in range(grad_accum):
                        try:
                            window.append(next(loader_iter))
                        except StopIteration:
                            break
                    if not window:
                        break
                    pre_ref_hs = None
                    pre_sft_hs = None
                    pre_sa_batch = None
                    pre_sa_ref_h = None
                    ref_w_gpu = None
                    ref_b_gpu = None
                    sft_w_gpu = None
                    sft_b_gpu = None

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

                step_loss_sum = 0.0
                step_tokens = 0

                for wb_idx, batch in enumerate(window):
                    input_ids = batch["input_ids"].to(device, non_blocking=True)
                    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                    labels = batch["labels"].to(device, non_blocking=True)
                    cur_pre_ref = (pre_ref_hs[wb_idx].to(device, non_blocking=True), ref_w_gpu, ref_b_gpu) if (pre_ref_hs is not None and ref_w_gpu is not None) else None
                    cur_pre_sft = (pre_sft_hs[wb_idx].to(device, non_blocking=True), sft_w_gpu, sft_b_gpu) if (pre_sft_hs is not None and sft_w_gpu is not None) else None

                    with accelerator.accumulate(student_wrapper):
                        is_last_mb = (wb_idx == len(window) - 1)
                        do_sync_now = accelerator.sync_gradients if split_offload_opt is None else is_last_mb
                        do_sa_now = (sa_iter is not None) and do_sync_now
                        if do_sa_now and not is_deepspeed:
                            # Defer DDP allreduce until after self-anchor microbatch so domain activations free first
                            with accelerator.no_sync(student_wrapper):
                                with accelerator.autocast():
                                    loss_sum, n_valid = compute_exact_anchored_loss(
                                        student_model=student_wrapper,
                                        ref_model=ref_model,
                                        sft_model=sft_model,
                                        input_ids=input_ids,
                                        attention_mask=attention_mask,
                                        labels=labels,
                                        alpha=eff_alpha_now,
                                        beta=args.beta,
                                        temperature=args.temperature,
                                        interp_space=eff_interp_space,
                                        logit_chunk_size=args.logit_chunk_size,
                                        token_alpha_mode=args.token_alpha_mode,
                                        token_alpha_min=args.token_alpha_min,
                                        token_alpha_max=args.token_alpha_max,
                                        token_alpha_tau=args.token_alpha_tau,
                                        token_kl_delta=args.token_kl_delta,
                                        return_sum=True,
                                        use_student_as_ref=use_student_as_ref,
                                        amid_alpha=args.amid_alpha,
                                        precomputed_ref=cur_pre_ref,
                                        precomputed_sft=cur_pre_sft,
                                    )
                                scaled_loss = (
                                    loss_sum * window_scale
                                    if window_scale is not None
                                    else loss_sum / max(n_valid, 1)
                                )
                                if split_offload_opt is not None:
                                    scaled_loss = scaled_loss / float(len(window))
                                accelerator.backward(scaled_loss)
                            loss_val = float(loss_sum.detach().item())
                            del loss_sum, scaled_loss, input_ids, attention_mask, labels, cur_pre_ref, cur_pre_sft
                            sa_batch = pre_sa_batch if pre_sa_batch is not None else next(sa_iter)
                            sa_ids = sa_batch["input_ids"].to(device, non_blocking=True)
                            sa_mask = sa_batch["attention_mask"].to(device, non_blocking=True)
                            sa_labels = sa_batch["labels"].to(device, non_blocking=True)
                            cur_pre_sa = (pre_sa_ref_h.to(device, non_blocking=True), ref_w_gpu, ref_b_gpu) if (pre_sa_ref_h is not None and ref_w_gpu is not None) else None
                            with accelerator.autocast():
                                sa_loss_sum, sa_n_valid = compute_exact_ref_kl_loss(
                                    student_model=student_wrapper,
                                    ref_model=ref_model,
                                    input_ids=sa_ids,
                                    attention_mask=sa_mask,
                                    labels=sa_labels,
                                    beta=args.beta,
                                    temperature=args.temperature,
                                    logit_chunk_size=args.logit_chunk_size,
                                    return_sum=True,
                                    precomputed_ref=cur_pre_sa,
                                )
                            sa_loss_mean = sa_loss_sum / max(sa_n_valid, 1)
                            sa_mult = args.self_anchor_reg_weight if split_offload_opt is not None else (args.self_anchor_reg_weight * float(grad_accum))
                            scaled_sa_loss = sa_loss_mean * sa_mult
                            accelerator.backward(scaled_sa_loss)
                            running_sa_loss_sum += float(sa_loss_sum.detach().item())
                            running_sa_tokens += sa_n_valid
                            del sa_loss_sum, sa_loss_mean, scaled_sa_loss, sa_ids, sa_mask, sa_labels, sa_batch, cur_pre_sa
                        else:
                            with accelerator.autocast():
                                loss_sum, n_valid = compute_exact_anchored_loss(
                                    student_model=student_wrapper,
                                    ref_model=ref_model,
                                    sft_model=sft_model,
                                    input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    labels=labels,
                                    alpha=eff_alpha_now,
                                    beta=args.beta,
                                    temperature=args.temperature,
                                    interp_space=eff_interp_space,
                                    logit_chunk_size=args.logit_chunk_size,
                                    token_alpha_mode=args.token_alpha_mode,
                                    token_alpha_min=args.token_alpha_min,
                                    token_alpha_max=args.token_alpha_max,
                                    token_alpha_tau=args.token_alpha_tau,
                                    token_kl_delta=args.token_kl_delta,
                                    return_sum=True,
                                    use_student_as_ref=use_student_as_ref,
                                    amid_alpha=args.amid_alpha,
                                    precomputed_ref=cur_pre_ref,
                                    precomputed_sft=cur_pre_sft,
                                )
                            scaled_loss = (
                                loss_sum * window_scale
                                if window_scale is not None
                                else loss_sum / max(n_valid, 1)
                            )
                            if split_offload_opt is not None:
                                scaled_loss = scaled_loss / float(len(window))
                            if do_sa_now and is_deepspeed:
                                sa_batch = pre_sa_batch if pre_sa_batch is not None else next(sa_iter)
                                sa_ids = sa_batch["input_ids"].to(device, non_blocking=True)
                                sa_mask = sa_batch["attention_mask"].to(device, non_blocking=True)
                                sa_labels = sa_batch["labels"].to(device, non_blocking=True)
                                with accelerator.autocast():
                                    sa_loss_sum, sa_n_valid = compute_exact_ref_kl_loss(
                                        student_model=student_wrapper,
                                        ref_model=ref_model,
                                        input_ids=sa_ids,
                                        attention_mask=sa_mask,
                                        labels=sa_labels,
                                        beta=args.beta,
                                        temperature=args.temperature,
                                        logit_chunk_size=args.logit_chunk_size,
                                        return_sum=True,
                                    )
                                sa_loss_mean = sa_loss_sum / max(sa_n_valid, 1)
                                scaled_loss = scaled_loss + sa_loss_mean * (
                                    args.self_anchor_reg_weight * float(grad_accum)
                                )
                                running_sa_loss_sum += float(sa_loss_sum.detach().item())
                                running_sa_tokens += sa_n_valid
                                del sa_loss_sum, sa_loss_mean, sa_ids, sa_mask, sa_labels, sa_batch
                            accelerator.backward(scaled_loss)
                            loss_val = float(loss_sum.detach().item())
                            del loss_sum, scaled_loss, input_ids, attention_mask, labels, cur_pre_ref, cur_pre_sft
                        if do_sync_now and args.l2_sp_weight > 0.0:
                            unw_l2 = accelerator.unwrap_model(student_wrapper).model
                            ref_p_map = dict(ref_model.named_parameters()) if args.mode in ("oneshot", "static") else None
                            for pname, param in unw_l2.named_parameters():
                                if param.grad is None:
                                    continue
                                if ref_p_map is not None and pname in ref_p_map:
                                    base_t = ref_p_map[pname].detach()
                                    if base_t.dtype != param.dtype:
                                        base_t = base_t.to(dtype=param.dtype)
                                elif pname in base_cpu_state:
                                    base_t = base_cpu_state[pname].to(device=param.device, dtype=param.dtype, non_blocking=True)
                                else:
                                    continue
                                param.grad.add_(param.detach() - base_t, alpha=args.l2_sp_weight)
                        if split_offload_opt is not None:
                            if do_sync_now:
                                del ref_w_gpu, ref_b_gpu, sft_w_gpu, sft_b_gpu, pre_ref_hs, pre_sft_hs, pre_sa_ref_h
                                ref_w_gpu = ref_b_gpu = sft_w_gpu = sft_b_gpu = None
                                pre_ref_hs = pre_sft_hs = pre_sa_ref_h = None
                                split_offload_opt.step_with_clip(args.max_grad_norm)
                                lr_scheduler.step()
                        else:
                            if accelerator.sync_gradients:
                                accelerator.clip_grad_norm_(student_wrapper.parameters(), args.max_grad_norm)
                            optimizer.step()
                            if accelerator.sync_gradients:
                                lr_scheduler.step()
                            optimizer.zero_grad()

                    running_loss_sum += loss_val
                    running_tokens += n_valid
                    step_loss_sum += loss_val
                    step_tokens += n_valid
                    pbar.update(1)
                    if do_sync_now:
                        global_step += 1
                        if use_student_as_ref:
                            step_stats = accelerator.reduce(
                                torch.tensor([step_loss_sum, float(step_tokens)], device=device, dtype=torch.float64),
                                reduction="sum",
                            )
                            cur_J = float(step_stats[0].item() / max(step_stats[1].item(), 1.0))
                            delta_n = 1.0 if taid_prev_loss is None else (taid_prev_loss - cur_J) / (taid_prev_loss + 1e-8)
                            taid_m = args.taid_beta * taid_m + (1.0 - args.taid_beta) * delta_n
                            sig_m = 1.0 / (1.0 + math.exp(-max(min(taid_m, 40.0), -40.0)))
                            t_lin = args.taid_t_start + (args.taid_t_end - args.taid_t_start) * min(
                                1.0, float(global_step) / float(max(total_opt_steps, 1))
                            )
                            online_t = min(
                                args.taid_t_end,
                                max(t_lin, online_t + args.taid_alpha * sig_m * (1.0 - online_t)),
                            )
                            taid_prev_loss = cur_J
                        if accelerator.is_main_process and global_step % args.log_steps == 0:
                            avg_l = running_loss_sum / max(running_tokens, 1)
                            cur_lr = lr_scheduler.get_last_lr()[0]
                            if sa_iter is not None:
                                avg_sa = running_sa_loss_sum / max(running_sa_tokens, 1)
                                pbar.set_postfix(loss=f"{avg_l:.4f}", sa=f"{avg_sa:.4f}", lr=f"{cur_lr:.2e}")
                                running_sa_loss_sum = 0.0
                                running_sa_tokens = 0
                            elif use_student_as_ref:
                                pbar.set_postfix(loss=f"{avg_l:.4f}", t=f"{online_t:.3f}", lr=f"{cur_lr:.2e}")
                            else:
                                pbar.set_postfix(loss=f"{avg_l:.4f}", lr=f"{cur_lr:.2e}")
                            running_loss_sum = 0.0
                            running_tokens = 0
            pbar.close()

            epoch_num = epoch + 1
            if (
                args.save_every_epochs > 0
                and args.mode == "oneshot"
                and epoch_num % args.save_every_epochs == 0
                and epoch_num < eff_epochs
            ):
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    unw_mid = accelerator.unwrap_model(student_wrapper).model
                    ep_ckpt_dir = os.path.join(run_dir, f"epoch_{epoch_num}")
                    save_checkpoint_with_dtype(unw_mid, tokenizer, ep_ckpt_dir, save_dtype, student_dtype)
                    if keep_ref_on_cpu:
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        ref_model.to(device)
                    mid_metrics: dict[str, Any] = {
                        "stage": stage_t,
                        "epoch": epoch_num,
                        "label": f"epoch_{epoch_num}",
                        "mode": args.mode,
                        "online_kd_mode": args.online_kd_mode,
                        "stage_alpha": online_t if use_student_as_ref else cur_stage_alpha,
                        "stage_opt_steps": global_step,
                    }
                    mid_dom = evaluate_domain_probe(
                        student_model=unw_mid,
                        ref_model=ref_model,
                        sft_model=sft_model,
                        probe_loader=domain_probe_loader,
                        device=device,
                        alpha=online_t if use_student_as_ref else cur_stage_alpha,
                        beta=args.beta,
                        temperature=args.temperature,
                        interp_space="logit" if eff_interp_space == "power" else eff_interp_space,
                        logit_chunk_size=args.logit_chunk_size,
                    )
                    mid_metrics.update(mid_dom)
                    mid_metrics.update(compute_parameter_drift(unw_mid, ref_model))
                    if general_probe_loader is not None:
                        if keep_ref_on_cpu:
                            sft_model.to("cpu")
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        mid_gen = evaluate_general_probe(
                            student_model=unw_mid,
                            base_model=ref_model,
                            probe_loader=general_probe_loader,
                            device=device,
                            temperature=args.temperature,
                            logit_chunk_size=args.logit_chunk_size,
                        )
                        mid_metrics.update(mid_gen)
                    if keep_ref_on_cpu:
                        ref_model.to("cpu")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        if general_probe_loader is not None:
                            sft_model.to(device)
                    with open(metrics_file, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps(mid_metrics) + "\n")
                    accelerator.print(f"[Epoch {epoch_num} Diagnostics] {json.dumps(mid_metrics)}")
                    unw_mid.train()
                accelerator.wait_for_everyone()

        accelerator.wait_for_everyone()

        # 5. Stage-boundary mechanism probes (zero extra GPU VRAM!)
        unwrapped_student = accelerator.unwrap_model(student_wrapper).model
        if split_offload_opt is not None:
            split_offload_opt.release()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if accelerator.is_main_process:
            if stage_t == eff_stages - 1:
                final_dir = os.path.join(run_dir, "final_model")
                save_checkpoint_with_dtype(unwrapped_student, tokenizer, final_dir, save_dtype, student_dtype)
            if keep_ref_on_cpu and not args.offload_frozen_to_cpu:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                ref_model.to(device)
            stage_metrics: dict[str, Any] = {
                "stage": stage_t,
                "mode": args.mode,
                "stage_alpha_mode": args.stage_alpha_mode,
                "stage_alpha": cur_stage_alpha,
                "cum_eta": cur_cum_eta,
                "stage_peak_lr": stage_lr,
                "stage_step_scale": stage_step_scale,
                "stage_opt_steps": global_step,
                "stage_full_opt_steps": full_stage_opt_steps,
                "self_anchor_reg_weight": args.self_anchor_reg_weight,
            }
            if stage_alpha_info is not None:
                if use_equal_kl_stage:
                    stage_metrics["stage_kl_delta_target"] = stage_alpha_info["target_kl_delta"]
                    stage_metrics["stage_kl_delta_achieved"] = stage_alpha_info["achieved_kl_delta"]
                    stage_metrics["stage_alpha_clamped"] = stage_alpha_info["clamped"]
                elif use_thermo_equal_kl_stage:
                    stage_metrics["thermo_raw_alpha"] = stage_alpha_info["raw_alpha"]
                    stage_metrics["thermo_a_end"] = stage_alpha_info["a_end"]
                    stage_metrics["thermo_d_current"] = stage_alpha_info["d_current"]
                    stage_metrics["thermo_d_target"] = stage_alpha_info["d_target"]
                    stage_metrics["thermo_arc_rem"] = stage_alpha_info["arc_rem"]
                    stage_metrics["thermo_arc_step_target"] = stage_alpha_info["arc_step_target"]
                    stage_metrics["thermo_arc_step_achieved"] = stage_alpha_info["arc_step_achieved"]
                    stage_metrics["thermo_base_arc_step"] = stage_alpha_info["base_arc_step"]
                    stage_metrics["thermo_debt_capped"] = stage_alpha_info["debt_capped"]
                    stage_metrics["stage_alpha_clamped"] = stage_alpha_info["clamped"]
                elif use_tmsc_stage:
                    stage_metrics["tmsc_pacing_mode"] = args.tmsc_pacing_mode
                    stage_metrics["tmsc_alpha_eq"] = stage_alpha_info["alpha_eq"]
                    stage_metrics["tmsc_alpha_eq_peak"] = stage_alpha_info["alpha_eq_peak"]
                    stage_metrics["tmsc_max_surplus"] = stage_alpha_info["max_surplus"]
                    stage_metrics["tmsc_lr_scale"] = stage_alpha_info["lr_scale"]
                    stage_metrics["tmsc_step_scale"] = stage_alpha_info["step_scale"]
                    stage_metrics["tmsc_step_div0"] = stage_alpha_info["step_div0"]
                    stage_metrics["tmsc_d_pt_0"] = stage_alpha_info["d_pt_0"]
                    stage_metrics["tmsc_achieved_delta_eta"] = stage_alpha_info["achieved_delta_eta"]
                    stage_metrics["tmsc_delta_eta0"] = stage_alpha_info["delta_eta0"]
                    stage_metrics["tmsc_achieved_div"] = stage_alpha_info["achieved_div"]
                    stage_metrics["tmsc_achieved_base_div_delta"] = stage_alpha_info["achieved_base_div_delta"]
                    stage_metrics["tmsc_debt_capped"] = stage_alpha_info["debt_capped"]
                    stage_metrics["stage_alpha_clamped"] = stage_alpha_info["clamped"]
            # (a) Domain probe while ref_model is still p_t (also computes exact D_beta(p_{t+1} || p_0) via tmsc_base_cache)
            dom_m = evaluate_domain_probe(
                student_model=unwrapped_student,
                ref_model=ref_model,
                sft_model=sft_model,
                probe_loader=domain_probe_loader,
                device=device,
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
                base_probe_cache=tmsc_base_cache if use_tmsc_stage else None,
                offload_models=args.offload_frozen_to_cpu,
            )
            stage_metrics.update(dom_m)

            # (b) Temporarily load base weights into ref_model for exact parameter & general-domain drift
            if args.offload_frozen_to_cpu:
                sft_model.to("cpu")
                torch.cuda.empty_cache()
                ref_model.load_state_dict(base_cpu_state, strict=True)
                ref_model.to(device)
            else:
                ref_model.load_state_dict(base_cpu_state, strict=True)
            stage_metrics.update(compute_parameter_drift(unwrapped_student, ref_model))
            if use_tmsc_stage and self_anchor_loader is not None:
                sa_m = evaluate_general_probe(
                    student_model=unwrapped_student,
                    base_model=ref_model,
                    probe_loader=self_anchor_loader,
                    device=device,
                    temperature=args.temperature,
                    logit_chunk_size=args.logit_chunk_size,
                )
                cur_sa_kl = float(sa_m["general_kl_base_to_p"])
                cur_dom_base_div = float(dom_m.get("domain_div_from_base_beta", dom_m["domain_step_div_beta"]))
                delta_gen_kl = max(0.0, cur_sa_kl - tmsc_prev_sa_kl)
                delta_dom_base_div = cur_dom_base_div - tmsc_prev_dom_base_div

                # Origin-consistent chord-marginal susceptibility with small-step secant guard
                # (eliminates the artificial (2t + 1) blow-up from dividing chord KL by local step KL)
                mu_secant = cur_sa_kl / max(cur_dom_base_div, 1e-4)
                if delta_dom_base_div >= 0.02:
                    mu_obs = delta_gen_kl / delta_dom_base_div
                elif delta_dom_base_div > 0.0:
                    w_chord = delta_dom_base_div / 0.02
                    mu_chord = delta_gen_kl / max(delta_dom_base_div, 1e-4)
                    mu_obs = w_chord * mu_chord + (1.0 - w_chord) * mu_secant
                else:
                    mu_obs = mu_secant

                tmsc_mu_bar = (1.0 - args.tmsc_ema_rho) * tmsc_mu_bar + args.tmsc_ema_rho * mu_obs
                tmsc_prev_sa_kl = cur_sa_kl
                tmsc_prev_dom_base_div = cur_dom_base_div
                stage_metrics["self_anchor_kl_base_to_p"] = cur_sa_kl
                stage_metrics["tmsc_mu_secant"] = float(mu_secant)
                stage_metrics["tmsc_mu_obs"] = float(mu_obs)
                stage_metrics["tmsc_mu_bar"] = float(tmsc_mu_bar)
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
                save_checkpoint_with_dtype(unwrapped_student, tokenizer, stage_ckpt_dir, save_dtype, student_dtype)

        accelerator.wait_for_everyone()

        # 6. Snapshot updated student weights on CPU in full student_dtype and refresh ref_model for next stage
        current_student_cpu_state = {
            k: v.detach().cpu().to(student_dtype).clone() for k, v in unwrapped_student.state_dict().items()
        }
        if args.mode == "anchored":
            ref_model.load_state_dict(current_student_cpu_state, strict=True)
        elif args.mode == "static":
            ref_model.load_state_dict(base_cpu_state, strict=True)

        # Save final model after last stage (already saved before probes above if main process)
        if stage_t == eff_stages - 1 and accelerator.is_main_process:
            final_dir = os.path.join(run_dir, "final_model")
            if not os.path.isdir(final_dir):
                save_checkpoint_with_dtype(unwrapped_student, tokenizer, final_dir, save_dtype, student_dtype)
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
        loader_iter = pbar = window = batch = total_window_tokens = window_scale = sa_iter = None
        accelerator.free_memory()
        gc.collect()
        _malloc_trim()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if accelerator.is_main_process and torch.cuda.is_available():
            alloc_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
            resv_gb = torch.cuda.memory_reserved(device) / (1024 ** 3)
            accelerator.print(f"[Stage {stage_t} Cleanup] GPU memory allocated={alloc_gb:.2f} GiB | reserved={resv_gb:.2f} GiB")


if __name__ == "__main__":
    main()
