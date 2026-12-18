import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def unwrap_backbone_and_head(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Extracts the transformer decoder backbone and output lm_head from any CausalLM wrapper."""
    unwrapped = model.module if hasattr(model, "module") else model
    if hasattr(unwrapped, "get_decoder") and unwrapped.get_decoder() is not None:
        backbone = unwrapped.get_decoder()
    else:
        prefix = getattr(unwrapped, "base_model_prefix", "model")
        backbone = getattr(unwrapped, prefix, unwrapped)
    head = unwrapped.get_output_embeddings()
    return backbone, head


@torch.no_grad()
def compute_token_alpha(
    z_ref: torch.Tensor,
    z_sft: torch.Tensor,
    alpha: float,
    token_alpha_mode: str = "fixed",
    token_alpha_min: float = 0.05,
    token_alpha_max: float = 0.90,
    token_alpha_tau: float = 0.15,
    target_ids: torch.Tensor | None = None,
    token_kl_delta: float = 0.10,
) -> torch.Tensor:
    """
    Computes per-token interpolation weight alpha_t(h) of shape [N_chunk, 1] in float32.
    - 'fixed':        constant scalar alpha (original Anchored Learning).
    - 'jsd_gate':     gates alpha by symmetric JSD(p_ref, p_sft) in [0, ln 2];
                      high alpha on domain-divergent tokens, low alpha on shared general tokens.
    - 'entropy_gain': gates alpha by max(0, H(p_ref) - H(p_sft));
                      high alpha only where SFT is strictly more confident than ref/base.
    - 'excess_prob':  closed-form likelihood attribution max(0, 1 - p_ref(y*) / p_sft(y*));
                      zero update wherever ref already predicts y* at least as well as SFT.
    - 'kl_trust':     closed-form KL trust-region step min(1, delta / (KL(p_sft || p_ref) + eps));
                      guarantees KL(q_alpha || p_ref) <= delta in probability space.
    - 'trust_excess': combines 'excess_prob' and 'kl_trust' via elementwise minimum.
    """
    n_tok = z_ref.size(0)
    if token_alpha_mode == "fixed":
        return torch.full((n_tok, 1), float(alpha), device=z_ref.device, dtype=torch.float32)

    log_p_ref = F.log_softmax(z_ref, dim=-1)
    log_p_sft = F.log_softmax(z_sft, dim=-1)
    p_ref = log_p_ref.exp()
    p_sft = log_p_sft.exp()

    if token_alpha_mode in ("excess_prob", "kl_trust", "trust_excess"):
        alpha_excess = None
        alpha_trust = None
        if token_alpha_mode in ("excess_prob", "trust_excess"):
            if target_ids is None:
                raise ValueError(f"token_alpha_mode='{token_alpha_mode}' requires target_ids.")
            idx = target_ids.unsqueeze(-1)
            log_p_ref_y = log_p_ref.gather(dim=-1, index=idx)
            log_p_sft_y = log_p_sft.gather(dim=-1, index=idx)
            log_ratio = (log_p_ref_y - log_p_sft_y).clamp(max=0.0)
            alpha_excess = (1.0 - torch.exp(log_ratio)).clamp(0.0, 1.0)
        if token_alpha_mode in ("kl_trust", "trust_excess"):
            kl_sft_to_ref = (p_sft * (log_p_sft - log_p_ref)).sum(dim=-1, keepdim=True).clamp(min=0.0)
            delta = max(float(token_kl_delta), 1e-6)
            alpha_trust = (delta / (kl_sft_to_ref + 1e-6)).clamp(0.0, 1.0)
        if token_alpha_mode == "excess_prob":
            return alpha_excess
        if token_alpha_mode == "kl_trust":
            return alpha_trust
        return torch.minimum(alpha_excess, alpha_trust)

    tau = max(float(token_alpha_tau), 1e-6)
    if token_alpha_mode == "jsd_gate":
        log_half = -math.log(2.0)
        log_m = torch.logsumexp(torch.stack([log_p_ref + log_half, log_p_sft + log_half], dim=0), dim=0)
        kl_ref = (p_ref * (log_p_ref - log_m)).sum(dim=-1, keepdim=True)
        kl_sft = (p_sft * (log_p_sft - log_m)).sum(dim=-1, keepdim=True)
        score = (0.5 * (kl_ref + kl_sft)).clamp(min=0.0)
    elif token_alpha_mode == "entropy_gain":
        h_ref = -(p_ref * log_p_ref).sum(dim=-1, keepdim=True)
        h_sft = -(p_sft * log_p_sft).sum(dim=-1, keepdim=True)
        score = (h_ref - h_sft).clamp(min=0.0)
    else:
        raise ValueError(f"Unknown token_alpha_mode: {token_alpha_mode}")

    gate = 1.0 - torch.exp(-score / tau)
    return float(token_alpha_min) + (float(token_alpha_max) - float(token_alpha_min)) * gate


def _compute_anchor_log_probs(
    z_ref: torch.Tensor,
    z_sft: torch.Tensor,
    alpha: float | torch.Tensor,
    interp_space: str,
    amid_alpha: float = 0.5,
) -> torch.Tensor:
    """Computes exact full-vocabulary log q^{(t)} in float32 (supports scalar or [N, 1] token alpha).
    - 'logit': e-mixture (geometric / logit-space interpolation, AMiD alpha=0).
    - 'prob':  m-mixture (arithmetic / probability-space interpolation, AMiD alpha=1).
    - 'power': AMiD generalized alpha-mixture r(x) ∝ ((1-lam)*p_ref(x)^a + lam*p_sft(x)^a)^(1/a).
    """
    if interp_space == "logit" or (interp_space == "power" and abs(float(amid_alpha)) < 1e-4):
        # Geometric mixture (e-geodesic): q ∝ p_ref^(1-alpha(h)) * p_sft^alpha(h)
        z_q = (1.0 - alpha) * z_ref + alpha * z_sft
        return F.log_softmax(z_q, dim=-1)
    elif interp_space == "prob" or (interp_space == "power" and abs(float(amid_alpha) - 1.0) < 1e-4):
        # Arithmetic mixture (m-geodesic): q = (1-alpha(h)) * p_ref + alpha(h) * p_sft
        log_p_ref = F.log_softmax(z_ref, dim=-1)
        log_p_sft = F.log_softmax(z_sft, dim=-1)
        if not isinstance(alpha, torch.Tensor):
            if alpha <= 0.0:
                return log_p_ref
            if alpha >= 1.0:
                return log_p_sft
            alpha_t = torch.tensor(alpha, device=z_ref.device, dtype=torch.float32)
        else:
            alpha_t = alpha.clamp(1e-6, 1.0 - 1e-6)
        log_w_ref = torch.log(1.0 - alpha_t)
        log_w_sft = torch.log(alpha_t)
        return torch.logsumexp(torch.stack([log_w_ref + log_p_ref, log_w_sft + log_p_sft], dim=0), dim=0)
    elif interp_space == "power":
        a_pow = float(amid_alpha)
        log_p_ref = F.log_softmax(z_ref, dim=-1)
        log_p_sft = F.log_softmax(z_sft, dim=-1)
        if not isinstance(alpha, torch.Tensor):
            if alpha <= 0.0:
                return log_p_ref
            if alpha >= 1.0:
                return log_p_sft
            alpha_t = torch.tensor(alpha, device=z_ref.device, dtype=torch.float32)
        else:
            alpha_t = alpha.clamp(1e-6, 1.0 - 1e-6)
        if a_pow < 0.0:
            log_p_ref = log_p_ref.clamp(min=-30.0)
            log_p_sft = log_p_sft.clamp(min=-30.0)
        log_w_ref = torch.log(1.0 - alpha_t)
        log_w_sft = torch.log(alpha_t)
        u = torch.logsumexp(
            torch.stack([log_w_ref + a_pow * log_p_ref, log_w_sft + a_pow * log_p_sft], dim=0),
            dim=0,
        ) / a_pow
        return F.log_softmax(u, dim=-1)
    else:
        raise ValueError(f"Unknown interp_space: {interp_space}")


def compute_token_divergence_beta(
    log_p: torch.Tensor,
    log_q: torch.Tensor,
    beta: float = 0.0,
    clamp_min: bool = True,
) -> torch.Tensor:
    """
    Returns exact per-token D_beta(q || p) of shape [N_chunk] in float32:
    - beta == 0.0: Forward KL(q || p)
    - beta == 1.0: Reverse KL(p || q)
    - 0 < beta < 1: Generalized JSD_beta(q || p)
    Set `clamp_min=False` in differentiable training paths to preserve exact gradients.
    """
    if beta == 0.0:
        div_tok = F.kl_div(log_p, log_q, reduction="none", log_target=True).sum(dim=-1)
    elif beta == 1.0:
        div_tok = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(dim=-1)
    else:
        b_t = torch.tensor(beta, device=log_p.device, dtype=torch.float32)
        log_m = torch.logsumexp(
            torch.stack([log_p + torch.log(1.0 - b_t), log_q + torch.log(b_t)], dim=0),
            dim=0,
        )
        kl_q = F.kl_div(log_m, log_q, reduction="none", log_target=True).sum(dim=-1)
        kl_p = F.kl_div(log_m, log_p, reduction="none", log_target=True).sum(dim=-1)
        div_tok = beta * kl_q + (1.0 - beta) * kl_p
    return div_tok.clamp(min=0.0) if clamp_min else div_tok


def _chunk_divergence_step(
    s_h: torch.Tensor,
    s_weight: torch.Tensor,
    s_bias: torch.Tensor | None,
    ref_h: torch.Tensor | None,
    ref_weight: torch.Tensor | None,
    ref_bias: torch.Tensor | None,
    sft_h: torch.Tensor | None,
    sft_weight: torch.Tensor | None,
    sft_bias: torch.Tensor | None,
    target_ids: torch.Tensor | None,
    alpha: float,
    beta: float,
    temperature: float,
    interp_space: str,
    token_alpha_mode: str = "fixed",
    token_alpha_min: float = 0.05,
    token_alpha_max: float = 0.90,
    token_alpha_tau: float = 0.15,
    token_kl_delta: float = 0.10,
    amid_alpha: float = 0.5,
) -> torch.Tensor:
    """Exact full-vocabulary Forward KL / Reverse KL / Generalized JSD for one token chunk."""
    if not torch.is_autocast_enabled() and s_h.dtype != s_weight.dtype:
        s_h = s_h.to(s_weight.dtype)
    z_s = F.linear(s_h, s_weight, s_bias).float() / temperature
    log_p = F.log_softmax(z_s, dim=-1)

    with torch.no_grad():
        if token_alpha_mode == "fixed" and alpha >= 1.0 and sft_h is not None and sft_weight is not None:
            if not torch.is_autocast_enabled() and sft_h.dtype != sft_weight.dtype:
                sft_h = sft_h.to(sft_weight.dtype)
            z_sft = F.linear(sft_h, sft_weight, sft_bias).float() / temperature
            log_q = F.log_softmax(z_sft, dim=-1)
            del z_sft
        else:
            if ref_h is None or ref_weight is None:
                # Online assistant distillation (TAID / AMiD): mix stopgrad(p_student) with p_sft
                z_ref = z_s.detach()
            else:
                if not torch.is_autocast_enabled() and ref_h.dtype != ref_weight.dtype:
                    ref_h = ref_h.to(ref_weight.dtype)
                z_ref = F.linear(ref_h, ref_weight, ref_bias).float() / temperature
            if sft_h is None or sft_weight is None or (token_alpha_mode == "fixed" and alpha <= 0.0):
                log_q = F.log_softmax(z_ref, dim=-1)
                del z_ref
            else:
                if not torch.is_autocast_enabled() and sft_h.dtype != sft_weight.dtype:
                    sft_h = sft_h.to(sft_weight.dtype)
                z_sft = F.linear(sft_h, sft_weight, sft_bias).float() / temperature
                alpha_eff: float | torch.Tensor = (
                    alpha
                    if token_alpha_mode == "fixed"
                    else compute_token_alpha(
                        z_ref,
                        z_sft,
                        alpha=alpha,
                        token_alpha_mode=token_alpha_mode,
                        token_alpha_min=token_alpha_min,
                        token_alpha_max=token_alpha_max,
                        token_alpha_tau=token_alpha_tau,
                        target_ids=target_ids,
                        token_kl_delta=token_kl_delta,
                    )
                )
                log_q = _compute_anchor_log_probs(
                    z_ref, z_sft, alpha=alpha_eff, interp_space=interp_space, amid_alpha=amid_alpha
                )
                del z_ref, z_sft

    return compute_token_divergence_beta(log_p, log_q, beta=beta, clamp_min=False).sum()


@torch.no_grad()
def extract_frozen_hidden_states(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Runs a frozen CausalLM backbone once and returns only valid response hidden states + lm_head params."""
    backbone, head = unwrap_backbone_and_head(model)
    out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    valid_h = out.last_hidden_state[:, :-1][valid_mask].contiguous()
    del out
    return valid_h, head.weight, getattr(head, "bias", None)


class AnchoredStudentWrapper(nn.Module):
    """
    Thin nn.Module wrapper around a CausalLM student so that ALL student forward passes
    (backbone + chunked exact full-vocabulary lm_head KL/JSD) execute INSIDE DDP / DeepSpeed
    `forward()`. This preserves distributed gradient synchronization, `no_sync()` accumulation,
    and zero-truncation chunked logit memory efficiency simultaneously.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        valid_targets: torch.Tensor,
        valid_ref_h: torch.Tensor | None,
        ref_weight: torch.Tensor | None,
        ref_bias: torch.Tensor | None,
        valid_sft_h: torch.Tensor | None,
        sft_weight: torch.Tensor | None,
        sft_bias: torch.Tensor | None,
        alpha: float,
        beta: float = 0.0,
        temperature: float = 1.0,
        interp_space: str = "logit",
        logit_chunk_size: int = 512,
        token_alpha_mode: str = "fixed",
        token_alpha_min: float = 0.05,
        token_alpha_max: float = 0.90,
        token_alpha_tau: float = 0.15,
        token_kl_delta: float = 0.10,
        return_sum: bool = False,
        amid_alpha: float = 0.5,
    ) -> torch.Tensor:
        s_backbone, s_head = unwrap_backbone_and_head(self.model)
        s_out = s_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        valid_s_h = s_out.last_hidden_state[:, :-1][valid_mask]
        del s_out

        s_w, s_b = s_head.weight, getattr(s_head, "bias", None)
        n_valid = valid_s_h.size(0)
        if n_valid == 0:
            return valid_s_h.sum() * 0.0 + s_w.sum() * 0.0

        total_div = torch.zeros((), device=valid_s_h.device, dtype=torch.float32)
        eff_temp = temperature if temperature > 0.0 else 1.0

        for c_start in range(0, n_valid, logit_chunk_size):
            c_end = min(c_start + logit_chunk_size, n_valid)
            s_h_c = valid_s_h[c_start:c_end]
            r_h_c = valid_ref_h[c_start:c_end] if valid_ref_h is not None else None
            t_h_c = valid_sft_h[c_start:c_end] if valid_sft_h is not None else None
            y_c = valid_targets[c_start:c_end]

            if valid_s_h.requires_grad:
                chunk_div = checkpoint(
                    _chunk_divergence_step,
                    s_h_c,
                    s_w,
                    s_b,
                    r_h_c,
                    ref_weight,
                    ref_bias,
                    t_h_c,
                    sft_weight,
                    sft_bias,
                    y_c,
                    alpha,
                    beta,
                    eff_temp,
                    interp_space,
                    token_alpha_mode,
                    token_alpha_min,
                    token_alpha_max,
                    token_alpha_tau,
                    token_kl_delta,
                    amid_alpha,
                    use_reentrant=False,
                )
            else:
                chunk_div = _chunk_divergence_step(
                    s_h_c,
                    s_w,
                    s_b,
                    r_h_c,
                    ref_weight,
                    ref_bias,
                    t_h_c,
                    sft_weight,
                    sft_bias,
                    y_c,
                    alpha,
                    beta,
                    eff_temp,
                    interp_space,
                    token_alpha_mode,
                    token_alpha_min,
                    token_alpha_max,
                    token_alpha_tau,
                    token_kl_delta,
                    amid_alpha,
                )
            total_div = total_div + chunk_div

        if return_sum:
            return total_div
        return total_div / n_valid


def compute_exact_anchored_loss(
    student_model: nn.Module,
    ref_model: nn.Module | None,
    sft_model: nn.Module | None,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    alpha: float,
    beta: float = 0.0,
    temperature: float = 1.0,
    interp_space: str = "logit",
    logit_chunk_size: int = 512,
    token_alpha_mode: str = "fixed",
    token_alpha_min: float = 0.05,
    token_alpha_max: float = 0.90,
    token_alpha_tau: float = 0.15,
    token_kl_delta: float = 0.10,
    return_sum: bool = False,
    use_student_as_ref: bool = False,
    amid_alpha: float = 0.5,
    precomputed_ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    precomputed_sft: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, int]:
    """
    Lossless, memory-efficient Anchored Learning loss:
    1. Runs frozen ref & SFT backbones sequentially under no_grad (halves peak activation VRAM),
       or consumes precomputed `(valid_h, lm_head_w, lm_head_b)` when frozen models are CPU-offloaded.
       Skips ref_model when use_student_as_ref=True (TAID/AMiD) or alpha>=1.0; skips sft_model when alpha<=0.0.
    2. Invokes `student_model(...)` directly through DDP / DeepSpeed `forward()` when wrapped
       with `AnchoredStudentWrapper`, preserving exact multi-GPU gradient sync and `no_sync()`.
    3. Computes exact full-vocabulary KL/JSD in token chunks with activation checkpointing,
       keeping peak logit memory under ~300MB with ZERO Top-K truncation error.
    """
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100  # [B, L-1]
    valid_targets = shift_labels[valid_mask]  # [N_valid]
    n_valid = int(valid_targets.numel())

    # 1. Frozen reference & SFT backbones sequentially (or consume precomputed hidden states)
    need_ref = (not use_student_as_ref) and (precomputed_ref is not None or ref_model is not None) and not (token_alpha_mode == "fixed" and alpha >= 1.0)
    need_sft = (precomputed_sft is not None or sft_model is not None) and not (token_alpha_mode == "fixed" and alpha <= 0.0)
    if need_ref:
        if precomputed_ref is not None:
            valid_ref_h, r_w, r_b = precomputed_ref
        else:
            assert ref_model is not None
            valid_ref_h, r_w, r_b = extract_frozen_hidden_states(ref_model, input_ids, attention_mask, valid_mask)
    else:
        valid_ref_h, r_w, r_b = None, None, None
    if need_sft:
        if precomputed_sft is not None:
            valid_sft_h, t_w, t_b = precomputed_sft
        else:
            assert sft_model is not None
            valid_sft_h, t_w, t_b = extract_frozen_hidden_states(sft_model, input_ids, attention_mask, valid_mask)
    else:
        valid_sft_h, t_w, t_b = None, None, None

    # 2. Student forward through DDP / DeepSpeed wrapper if wrapped, else direct wrapper call
    unwrapped = student_model.module if hasattr(student_model, "module") else student_model
    runner = student_model if isinstance(unwrapped, AnchoredStudentWrapper) else AnchoredStudentWrapper(student_model)

    loss = runner(
        input_ids=input_ids,
        attention_mask=attention_mask,
        valid_mask=valid_mask,
        valid_targets=valid_targets,
        valid_ref_h=valid_ref_h,
        ref_weight=r_w,
        ref_bias=r_b,
        valid_sft_h=valid_sft_h,
        sft_weight=t_w,
        sft_bias=t_b,
        alpha=alpha,
        beta=beta,
        temperature=temperature,
        interp_space=interp_space,
        logit_chunk_size=logit_chunk_size,
        token_alpha_mode=token_alpha_mode,
        token_alpha_min=token_alpha_min,
        token_alpha_max=token_alpha_max,
        token_alpha_tau=token_alpha_tau,
        token_kl_delta=token_kl_delta,
        return_sum=return_sum,
        amid_alpha=amid_alpha,
    )
    return loss, n_valid


def compute_exact_ref_kl_loss(
    student_model: nn.Module,
    ref_model: nn.Module | None,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    beta: float = 0.0,
    temperature: float = 1.0,
    logit_chunk_size: int = 512,
    return_sum: bool = False,
    precomputed_ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, int]:
    """
    Exact full-vocabulary stage-local self-anchor divergence D_beta(p_ref || p_student)
    (equivalent to alpha=0 Anchored Learning on OOD self-anchor support, skipping SFT forward).
    Executes through DDP/DeepSpeed-wrapped `AnchoredStudentWrapper` with zero extra VRAM.
    """
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    valid_targets = shift_labels[valid_mask]
    n_valid = int(valid_targets.numel())

    if precomputed_ref is not None:
        valid_ref_h, r_w, r_b = precomputed_ref
    else:
        assert ref_model is not None
        valid_ref_h, r_w, r_b = extract_frozen_hidden_states(ref_model, input_ids, attention_mask, valid_mask)

    unwrapped = student_model.module if hasattr(student_model, "module") else student_model
    runner = student_model if isinstance(unwrapped, AnchoredStudentWrapper) else AnchoredStudentWrapper(student_model)

    loss = runner(
        input_ids=input_ids,
        attention_mask=attention_mask,
        valid_mask=valid_mask,
        valid_targets=valid_targets,
        valid_ref_h=valid_ref_h,
        ref_weight=r_w,
        ref_bias=r_b,
        valid_sft_h=None,
        sft_weight=None,
        sft_bias=None,
        alpha=0.0,
        beta=beta,
        temperature=temperature,
        interp_space="logit",
        logit_chunk_size=logit_chunk_size,
        token_alpha_mode="fixed",
        return_sum=return_sum,
    )
    return loss, n_valid
