import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from losses import (
    _compute_anchor_log_probs,
    compute_token_alpha,
    compute_token_divergence_beta,
    unwrap_backbone_and_head,
)


@torch.no_grad()
def compute_parameter_drift(
    student_model: nn.Module,
    base_model: nn.Module,
) -> dict[str, float]:
    """
    Computes exact relative L2 weight drift ||theta - theta_base||_2 / ||theta_base||_2
    globally and broken down by module group (attention, mlp, embed/head).
    Both models should be on the same device (e.g., right after loading base weights into ref_model).
    """
    s_unwrapped = student_model.module if hasattr(student_model, "module") else student_model
    b_unwrapped = base_model.module if hasattr(base_model, "module") else base_model

    s_params = dict(s_unwrapped.named_parameters())
    b_params = dict(b_unwrapped.named_parameters())

    groups = {"global": [0.0, 0.0], "attn": [0.0, 0.0], "mlp": [0.0, 0.0], "other": [0.0, 0.0]}

    for name, s_p in s_params.items():
        if name not in b_params:
            continue
        b_p = b_params[name].to(device=s_p.device, dtype=torch.float32)
        diff_sq = float((s_p.float() - b_p).pow(2).sum().item())
        base_sq = float(b_p.pow(2).sum().item())

        groups["global"][0] += diff_sq
        groups["global"][1] += base_sq

        lname = name.lower()
        if any(k in lname for k in ("self_attn", "q_proj", "k_proj", "v_proj", "o_proj")):
            g = "attn"
        elif any(k in lname for k in ("mlp", "gate_proj", "up_proj", "down_proj")):
            g = "mlp"
        else:
            g = "other"
        groups[g][0] += diff_sq
        groups[g][1] += base_sq

    metrics: dict[str, float] = {}
    for g, (d_sq, b_sq) in groups.items():
        metrics[f"param_l2_diff_{g}"] = d_sq ** 0.5
        metrics[f"param_rel_drift_{g}"] = (d_sq ** 0.5) / max(b_sq ** 0.5, 1e-12)
    return metrics


@torch.no_grad()
def evaluate_domain_probe(
    student_model: nn.Module,
    ref_model: nn.Module,
    sft_model: nn.Module,
    probe_loader: DataLoader,
    device: torch.device,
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
    base_probe_cache: dict[str, Any] | None = None,
    offload_models: bool = False,
) -> dict[str, float]:
    """
    Evaluates exact Table-4 stage diagnostics on a fixed subset of target-domain samples:
    - eps_t:   E[ KL(q^{(t)} || p_{t+1}) ]  (projection error to current stage anchor)
    - U_t:     E[ TV(p_{t+1}, p_t) ]        (realized stage update in TV distance)
    - D_next:  E[ KL(p_{t+1} || p_sft) ]    (remaining KL distance to SFT endpoint)
    - nll_dom: E[ -log p_{t+1}(y | h) ]     (target-domain token NLL)
    - mean_alpha_t: E[ alpha_t(h) ]         (effective mean token anchor weight)
    - domain_step_div_beta: E[ D_beta(p_{t+1} || p_t) ] (realized stage divergence step)
    - domain_div_from_base_beta: E[ D_beta(p_{t+1} || p_0) ] (cumulative origin divergence when base_probe_cache is provided)
    """
    student_model.eval()
    ref_model.eval()
    sft_model.eval()

    s_backbone, s_head = unwrap_backbone_and_head(student_model)
    r_backbone, r_head = unwrap_backbone_and_head(ref_model)
    t_backbone, t_head = unwrap_backbone_and_head(sft_model)

    cached_r_h: list[torch.Tensor] | None = None
    cached_t_h: list[torch.Tensor] | None = None
    r_w_gpu: torch.Tensor | None = None
    r_b_gpu: torch.Tensor | None = None
    t_w_gpu: torch.Tensor | None = None
    t_b_gpu: torch.Tensor | None = None

    if offload_models:
        # Run sft and ref one at a time on GPU so 8B fits comfortably within 48GB VRAM alongside student
        s_was_gpu = next(student_model.parameters()).device.type == "cuda"
        if s_was_gpu:
            student_model.to("cpu")
            torch.cuda.empty_cache()

        cached_t_h = []
        sft_model.to(device)
        t_backbone, t_head = unwrap_backbone_and_head(sft_model)
        t_w_cpu = t_head.weight.detach().cpu().clone()
        t_b_cpu = t_head.bias.detach().cpu().clone() if getattr(t_head, "bias", None) is not None else None
        for batch in probe_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            valid_mask = batch["labels"][:, 1:].to(device, non_blocking=True) != -100
            if int(valid_mask.sum().item()) == 0:
                cached_t_h.append(torch.empty(0, dtype=torch.bfloat16))
            else:
                th = t_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
                cached_t_h.append(th.detach().cpu())
        sft_model.to("cpu")
        torch.cuda.empty_cache()

        cached_r_h = []
        ref_model.to(device)
        r_backbone, r_head = unwrap_backbone_and_head(ref_model)
        r_w_cpu = r_head.weight.detach().cpu().clone()
        r_b_cpu = r_head.bias.detach().cpu().clone() if getattr(r_head, "bias", None) is not None else None
        for batch in probe_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            valid_mask = batch["labels"][:, 1:].to(device, non_blocking=True) != -100
            if int(valid_mask.sum().item()) == 0:
                cached_r_h.append(torch.empty(0, dtype=torch.bfloat16))
            else:
                rh = r_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
                cached_r_h.append(rh.detach().cpu())
        ref_model.to("cpu")
        torch.cuda.empty_cache()

        student_model.to(device)
        s_backbone, s_head = unwrap_backbone_and_head(student_model)
        r_w_gpu = r_w_cpu.to(device)
        r_b_gpu = r_b_cpu.to(device) if r_b_cpu is not None else None
        t_w_gpu = t_w_cpu.to(device)
        t_b_gpu = t_b_cpu.to(device) if t_b_cpu is not None else None

    b_hidden_cpu: torch.Tensor | None = None
    b_w_gpu: torch.Tensor | None = None
    b_b_gpu: torch.Tensor | None = None
    if base_probe_cache is not None and base_probe_cache.get("hidden") is not None:
        b_hidden_cpu = base_probe_cache["hidden"]
        b_w_gpu = base_probe_cache["head_weight"].to(device=device, non_blocking=True)
        if base_probe_cache.get("head_bias") is not None:
            b_b_gpu = base_probe_cache["head_bias"].to(device=device, non_blocking=True)

    eff_temp = temperature if temperature > 0.0 else 1.0
    sum_eps = 0.0
    sum_tv = 0.0
    sum_d_sft = 0.0
    sum_nll = 0.0
    sum_alpha = 0.0
    sum_step_div = 0.0
    sum_base_div = 0.0
    total_tokens = 0

    try:
        for b_idx, batch in enumerate(probe_loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            shift_labels = labels[:, 1:]
            valid_mask = shift_labels != -100
            valid_targets = shift_labels[valid_mask]
            n_valid = int(valid_targets.numel())
            if n_valid == 0:
                continue

            s_h = s_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
            if offload_models and cached_r_h is not None and cached_t_h is not None:
                r_h = cached_r_h[b_idx].to(device, non_blocking=True)
                t_h = cached_t_h[b_idx].to(device, non_blocking=True)
            else:
                r_h = r_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
                t_h = t_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]

            for c_start in range(0, n_valid, logit_chunk_size):
                c_end = min(c_start + logit_chunk_size, n_valid)
                z_s = s_head(s_h[c_start:c_end]).float() / eff_temp
                if offload_models and r_w_gpu is not None and t_w_gpu is not None:
                    z_r = F.linear(r_h[c_start:c_end], r_w_gpu, r_b_gpu).float() / eff_temp
                    z_t = F.linear(t_h[c_start:c_end], t_w_gpu, t_b_gpu).float() / eff_temp
                else:
                    z_r = r_head(r_h[c_start:c_end]).float() / eff_temp
                    z_t = t_head(t_h[c_start:c_end]).float() / eff_temp
                y_c = valid_targets[c_start:c_end]

                log_p_s = F.log_softmax(z_s, dim=-1)
                log_p_r = F.log_softmax(z_r, dim=-1)
                log_p_t = F.log_softmax(z_t, dim=-1)
                alpha_tok = compute_token_alpha(
                    z_r,
                    z_t,
                    alpha=alpha,
                    token_alpha_mode=token_alpha_mode,
                    token_alpha_min=token_alpha_min,
                    token_alpha_max=token_alpha_max,
                    token_alpha_tau=token_alpha_tau,
                    target_ids=y_c,
                    token_kl_delta=token_kl_delta,
                )
                log_q = _compute_anchor_log_probs(z_r, z_t, alpha=alpha_tok, interp_space=interp_space)

                p_s = log_p_s.exp()
                p_r = log_p_r.exp()

                sum_eps += float(F.kl_div(log_p_s, log_q, reduction="sum", log_target=True).item())
                sum_tv += float((0.5 * (p_s - p_r).abs().sum(dim=-1)).sum().item())
                sum_d_sft += float(F.kl_div(log_p_t, log_p_s, reduction="sum", log_target=True).item())
                sum_nll += float(F.nll_loss(log_p_s, y_c, reduction="sum").item())
                sum_alpha += float(alpha_tok.sum().item())
                # NOTE on argument order: compute_token_divergence_beta(log_p, log_q, beta) computes D_beta(q || p).
                # Training minimizes D_beta(q_alpha || p_t), so realized step D_beta(p_{t+1} || p_t) passes
                # log_p=log_p_r (p_t) and log_q=log_p_s (p_{t+1}).
                sum_step_div += float(compute_token_divergence_beta(log_p=log_p_r, log_q=log_p_s, beta=beta).sum().item())

                if b_hidden_cpu is not None and b_w_gpu is not None:
                    b_h_c = b_hidden_cpu[total_tokens + c_start : total_tokens + c_end].to(
                        device=device, dtype=b_w_gpu.dtype, non_blocking=True
                    )
                    z_b = F.linear(b_h_c, b_w_gpu, b_b_gpu).float() / eff_temp
                    log_p_base = F.log_softmax(z_b, dim=-1)
                    sum_base_div += float(
                        compute_token_divergence_beta(log_p=log_p_base, log_q=log_p_s, beta=beta).sum().item()
                    )

            total_tokens += n_valid
    finally:
        del b_w_gpu, b_b_gpu, r_w_gpu, r_b_gpu, t_w_gpu, t_b_gpu, cached_r_h, cached_t_h

    denom = max(total_tokens, 1)
    result = {
        "domain_eps_kl_q_to_p": sum_eps / denom,
        "domain_U_tv_update": sum_tv / denom,
        "domain_D_kl_p_to_sft": sum_d_sft / denom,
        "domain_nll": sum_nll / denom,
        "domain_mean_alpha_t": sum_alpha / denom,
        "domain_step_div_beta": sum_step_div / denom,
        "domain_probe_tokens": total_tokens,
    }
    if b_hidden_cpu is not None:
        result["domain_div_from_base_beta"] = sum_base_div / denom
    return result


@torch.no_grad()
def evaluate_general_probe(
    student_model: nn.Module,
    base_model: nn.Module,
    probe_loader: DataLoader,
    device: torch.device,
    temperature: float = 1.0,
    logit_chunk_size: int = 512,
) -> dict[str, float]:
    """
    Measures out-of-domain (general-capability) distributional drift relative to the base model:
    - general_kl_base_to_p: E_{h_G}[ KL(p_base || p_t) ]  (forward KL drift from base)
    - general_kl_p_to_base: E_{h_G}[ KL(p_t || p_base) ]  (reverse KL drift from base)
    - general_tv_to_base:   E_{h_G}[ TV(p_t, p_base) ]    (total variation drift from base)
    - general_nll_p:        E_{h_G}[ -log p_t(y | h) ]    (general benchmark NLL)
    - general_nll_base:     E_{h_G}[ -log p_base(y | h) ] (base model reference NLL)
    """
    student_model.eval()
    base_model.eval()

    s_backbone, s_head = unwrap_backbone_and_head(student_model)
    b_backbone, b_head = unwrap_backbone_and_head(base_model)

    eff_temp = temperature if temperature > 0.0 else 1.0
    sum_kl_fwd = 0.0
    sum_kl_rev = 0.0
    sum_tv = 0.0
    sum_nll_s = 0.0
    sum_nll_b = 0.0
    total_tokens = 0

    for batch in probe_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100
        valid_targets = shift_labels[valid_mask]
        n_valid = int(valid_targets.numel())
        if n_valid == 0:
            continue

        s_h = s_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
        b_h = b_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]

        for c_start in range(0, n_valid, logit_chunk_size):
            c_end = min(c_start + logit_chunk_size, n_valid)
            z_s = s_head(s_h[c_start:c_end]).float() / eff_temp
            z_b = b_head(b_h[c_start:c_end]).float() / eff_temp
            y_c = valid_targets[c_start:c_end]

            log_p_s = F.log_softmax(z_s, dim=-1)
            log_p_b = F.log_softmax(z_b, dim=-1)
            p_s = log_p_s.exp()
            p_b = log_p_b.exp()

            sum_kl_fwd += float(F.kl_div(log_p_s, log_p_b, reduction="sum", log_target=True).item())
            sum_kl_rev += float(F.kl_div(log_p_b, log_p_s, reduction="sum", log_target=True).item())
            sum_tv += float((0.5 * (p_s - p_b).abs().sum(dim=-1)).sum().item())
            sum_nll_s += float(F.nll_loss(log_p_s, y_c, reduction="sum").item())
            sum_nll_b += float(F.nll_loss(log_p_b, y_c, reduction="sum").item())

        total_tokens += n_valid

    denom = max(total_tokens, 1)
    return {
        "general_kl_base_to_p": sum_kl_fwd / denom,
        "general_kl_p_to_base": sum_kl_rev / denom,
        "general_tv_to_base": sum_tv / denom,
        "general_nll_p": sum_nll_s / denom,
        "general_nll_base": sum_nll_b / denom,
        "general_nll_delta": (sum_nll_s - sum_nll_b) / denom,
        "general_probe_tokens": total_tokens,
    }


@torch.no_grad()
def solve_stage_alpha_equal_kl(
    ref_model: nn.Module,
    sft_model: nn.Module,
    probe_loader: DataLoader,
    device: torch.device,
    target_kl_delta: float | None = None,
    init_alpha: float = 0.10,
    alpha_min: float = 0.05,
    alpha_max: float = 0.90,
    grid_size: int = 21,
    temperature: float = 1.0,
    interp_space: str = "logit",
    logit_chunk_size: int = 512,
) -> dict[str, Any]:
    """
    Single-pass Equal-KL Continuation solver for stage-level scalar alpha_t.
    Solves:
        E_{h ~ probe}[ KL(q_{alpha_t}(. | h) || p_t(. | h)) ] = target_kl_delta
    using a single forward pass of (ref_model, sft_model) over `probe_loader`
    with chunked full-vocabulary evaluation on a hybrid log+linear alpha grid
    and monotone sqrt(KL)-space interpolation (since KL(q_alpha || p_t) ~ alpha^2).

    If `target_kl_delta` is None or <= 0, runs Stage-0 auto-calibration at `init_alpha`
    and returns the calibrated KL budget `target_kl_delta = E[KL(q_{init_alpha} || p_0)]`.
    """
    ref_model.eval()
    sft_model.eval()

    a_min = max(float(alpha_min), 1e-4)
    a_max = min(max(float(alpha_max), a_min), 1.0)
    auto_calibrate = target_kl_delta is None or float(target_kl_delta) <= 0.0

    if auto_calibrate:
        a_init = min(max(float(init_alpha), a_min), a_max)
        alpha_grid = sorted({a_min, a_init, a_max})
    else:
        n_total = max(int(grid_size), 5)
        n_log = max(n_total // 2, 3)
        n_lin = max(n_total - n_log, 3)
        log_lo, log_hi = math.log(a_min), math.log(a_max)
        log_pts = [math.exp(log_lo + (log_hi - log_lo) * i / (n_log - 1)) for i in range(n_log)]
        lin_pts = [a_min + (a_max - a_min) * i / (n_lin - 1) for i in range(n_lin)]
        merged = sorted(set([a_min, a_max] + [round(x, 6) for x in log_pts + lin_pts]))
        alpha_grid = sorted(set(min(max(x, a_min), a_max) for x in merged))

    r_backbone, r_head = unwrap_backbone_and_head(ref_model)
    t_backbone, t_head = unwrap_backbone_and_head(sft_model)

    eff_temp = temperature if temperature > 0.0 else 1.0
    kl_sums = [0.0 for _ in alpha_grid]
    total_tokens = 0

    for batch in probe_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            continue

        r_h = r_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
        t_h = t_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]

        for c_start in range(0, n_valid, logit_chunk_size):
            c_end = min(c_start + logit_chunk_size, n_valid)
            z_r = r_head(r_h[c_start:c_end]).float() / eff_temp
            z_t = t_head(t_h[c_start:c_end]).float() / eff_temp
            log_p_r = F.log_softmax(z_r, dim=-1)

            for idx, a in enumerate(alpha_grid):
                log_q = _compute_anchor_log_probs(z_r, z_t, alpha=a, interp_space=interp_space)
                kl_sums[idx] += float(F.kl_div(log_p_r, log_q, reduction="sum", log_target=True).item())

        total_tokens += n_valid

    denom = max(total_tokens, 1)
    kl_grid = [max(s / denom, 0.0) for s in kl_sums]
    kl_at_min = kl_grid[0]
    kl_at_max = kl_grid[-1]

    if auto_calibrate:
        init_idx = alpha_grid.index(a_init)
        calibrated_delta = kl_grid[init_idx]
        return {
            "alpha": float(a_init),
            "target_kl_delta": float(calibrated_delta),
            "achieved_kl_delta": float(calibrated_delta),
            "kl_at_min": float(kl_at_min),
            "kl_at_max": float(kl_at_max),
            "clamped": "init",
            "probe_tokens": total_tokens,
        }

    delta = float(target_kl_delta)
    if delta <= kl_at_min:
        return {
            "alpha": float(alpha_grid[0]),
            "target_kl_delta": delta,
            "achieved_kl_delta": float(kl_at_min),
            "kl_at_min": float(kl_at_min),
            "kl_at_max": float(kl_at_max),
            "clamped": "min",
            "probe_tokens": total_tokens,
        }
    if delta >= kl_at_max:
        return {
            "alpha": float(alpha_grid[-1]),
            "target_kl_delta": delta,
            "achieved_kl_delta": float(kl_at_max),
            "kl_at_min": float(kl_at_min),
            "kl_at_max": float(kl_at_max),
            "clamped": "max",
            "probe_tokens": total_tokens,
        }

    # Find bracket [k, k+1] where kl_grid[k] <= delta <= kl_grid[k+1]
    solved_alpha = float(alpha_grid[-1])
    for k in range(len(alpha_grid) - 1):
        if kl_grid[k] <= delta <= kl_grid[k + 1]:
            g_lo = math.sqrt(kl_grid[k])
            g_hi = math.sqrt(kl_grid[k + 1])
            g_tgt = math.sqrt(delta)
            w = (g_tgt - g_lo) / max(g_hi - g_lo, 1e-12)
            w = min(max(w, 0.0), 1.0)
            solved_alpha = float(alpha_grid[k] + w * (alpha_grid[k + 1] - alpha_grid[k]))
            break

    return {
        "alpha": solved_alpha,
        "target_kl_delta": delta,
        "achieved_kl_delta": delta,
        "kl_at_min": float(kl_at_min),
        "kl_at_max": float(kl_at_max),
        "clamped": "none",
        "probe_tokens": total_tokens,
    }


def _token_divergence(log_p: torch.Tensor, log_q: torch.Tensor, beta: float = 0.0) -> torch.Tensor:
    """Computes exact per-token divergence D_beta(q || p) matching losses.py."""
    if beta == 0.0:
        return F.kl_div(log_p, log_q, reduction="none", log_target=True).sum(dim=-1).clamp(min=0.0)
    if beta == 1.0:
        return F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(dim=-1).clamp(min=0.0)
    b_t = torch.tensor(beta, device=log_p.device, dtype=torch.float32)
    log_m = torch.logsumexp(
        torch.stack([log_p + torch.log(1.0 - b_t), log_q + torch.log(b_t)], dim=0),
        dim=0,
    )
    kl_q = F.kl_div(log_m, log_q, reduction="none", log_target=True).sum(dim=-1)
    kl_p = F.kl_div(log_m, log_p, reduction="none", log_target=True).sum(dim=-1)
    return (beta * kl_q + (1.0 - beta) * kl_p).clamp(min=0.0)


def _psi_damp(d: torch.Tensor, tau_cap: float) -> torch.Tensor:
    """Strictly monotone, logarithmically bounded tail-outlier damping: psi(d) = tau * log(1 + d / tau)."""
    tau = max(float(tau_cap), 1e-6)
    return tau * torch.log1p(d.clamp(min=0.0) / tau)


@torch.no_grad()
def calibrate_thermo_equal_kl(
    ref_model: nn.Module,
    sft_model: nn.Module,
    probe_loader: DataLoader,
    device: torch.device,
    target_eta: float = 0.90,
    tail_quantile: float = 0.95,
    temperature: float = 1.0,
    interp_space: str = "logit",
    logit_chunk_size: int = 512,
) -> dict[str, Any]:
    """
    Stage-0 one-time calibration for Closed-Loop Thermodynamic Equal-KL Continuation (`thermo_equal_kl`).
    In a single pass over `probe_loader` at p_0 = p_base:
    1. Computes per-token KL(p_0 || p_sft) and sets tau_cap = Q_{tail_quantile} (default P95).
    2. Evaluates q_{eta*}(p_0, p_sft) and sets the target endpoint level-set:
           D_target = E[ psi(KL(q_{eta*}(p_0, p_sft) || p_sft)) ].
    """
    ref_model.eval()
    sft_model.eval()

    eta_star = min(max(float(target_eta), 1e-4), 1.0 - 1e-4)
    q_prob = min(max(float(tail_quantile), 0.50), 0.999)

    r_backbone, r_head = unwrap_backbone_and_head(ref_model)
    t_backbone, t_head = unwrap_backbone_and_head(sft_model)

    eff_temp = temperature if temperature > 0.0 else 1.0
    kl_p0_chunks: list[torch.Tensor] = []
    kl_qeta_chunks: list[torch.Tensor] = []
    total_tokens = 0

    for batch in probe_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            continue

        r_h = r_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
        t_h = t_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]

        for c_start in range(0, n_valid, logit_chunk_size):
            c_end = min(c_start + logit_chunk_size, n_valid)
            z_r = r_head(r_h[c_start:c_end]).float() / eff_temp
            z_t = t_head(t_h[c_start:c_end]).float() / eff_temp
            log_p0 = F.log_softmax(z_r, dim=-1)
            log_psft = F.log_softmax(z_t, dim=-1)
            log_q_eta = _compute_anchor_log_probs(z_r, z_t, alpha=eta_star, interp_space=interp_space)

            kl_p0_sft = F.kl_div(log_psft, log_p0, reduction="none", log_target=True).sum(dim=-1).clamp(min=0.0)
            kl_qeta_sft = F.kl_div(log_psft, log_q_eta, reduction="none", log_target=True).sum(dim=-1).clamp(min=0.0)

            kl_p0_chunks.append(kl_p0_sft.cpu())
            kl_qeta_chunks.append(kl_qeta_sft.cpu())

        total_tokens += n_valid

    if not kl_p0_chunks:
        return {
            "tau_cap": 1.0,
            "d_init": 0.0,
            "d_target": 0.0,
            "target_eta": eta_star,
            "tail_quantile": q_prob,
            "probe_tokens": 0,
        }

    all_kl_p0 = torch.cat(kl_p0_chunks, dim=0)
    all_kl_qeta = torch.cat(kl_qeta_chunks, dim=0)

    tau_cap = max(float(torch.quantile(all_kl_p0, q_prob).item()), 1e-4)
    d_init = float(_psi_damp(all_kl_p0, tau_cap).mean().item())
    d_target = float(_psi_damp(all_kl_qeta, tau_cap).mean().item())

    return {
        "tau_cap": tau_cap,
        "d_init": d_init,
        "d_target": d_target,
        "target_eta": eta_star,
        "tail_quantile": q_prob,
        "probe_tokens": total_tokens,
    }


@torch.no_grad()
def solve_stage_alpha_thermo_equal_kl(
    ref_model: nn.Module,
    sft_model: nn.Module,
    probe_loader: DataLoader,
    device: torch.device,
    remaining_stages: int,
    tau_cap: float,
    d_target: float,
    base_arc_step: float | None = None,
    debt_cap: float = 1.5,
    alpha_min: float = 0.02,
    alpha_max: float = 0.95,
    grid_size: int = 21,
    beta: float = 0.0,
    temperature: float = 1.0,
    interp_space: str = "logit",
    logit_chunk_size: int = 512,
) -> dict[str, Any]:
    """
    Closed-Loop Thermodynamic Equal-KL Continuation (`thermo_equal_kl`) stage solver.
    In a single pass over `probe_loader` from the actual current student p_t:
    1. Evaluates damped remaining distance D_t(a_k) = E[psi(KL(q_{a_k} || p_sft))] on a grid 0 = a_0 < ... < a_G = 1.
    2. Accumulates incremental Fisher-Rao arc-length:
           L_t(a_k) = sum_{j=1}^k sqrt(2 * E[psi(D_beta(q_{a_j} || q_{a_{j-1}}))]).
    3. Checks early completion (D_t(0) <= D_target).
    4. Solves endpoint a_end via D_t(a_end) = D_target and remaining arc-length L_rem = L_t(a_end).
    5. Sets target step Delta L_step = min(L_rem / R_t, debt_cap * Delta L_0) and inverts L_t(alpha_t) = Delta L_step.
    """
    ref_model.eval()
    sft_model.eval()

    a_min = max(float(alpha_min), 1e-4)
    a_max = min(max(float(alpha_max), a_min), 1.0)
    r_stages = max(int(remaining_stages), 1)

    n_total = max(int(grid_size), 7)
    n_log = max(n_total // 2, 3)
    n_lin = max(n_total - n_log, 3)
    lo_pos = min(max(a_min * 0.5, 1e-3), 0.05)
    log_lo, log_hi = math.log(lo_pos), math.log(1.0)
    log_pts = [math.exp(log_lo + (log_hi - log_lo) * i / (n_log - 1)) for i in range(n_log)]
    lin_pts = [i / (n_lin - 1) for i in range(n_lin)]
    alpha_grid = sorted(set([0.0, 1.0] + [round(min(max(x, 0.0), 1.0), 6) for x in log_pts + lin_pts]))

    r_backbone, r_head = unwrap_backbone_and_head(ref_model)
    t_backbone, t_head = unwrap_backbone_and_head(sft_model)

    eff_temp = temperature if temperature > 0.0 else 1.0
    d_sft_sums = [0.0 for _ in alpha_grid]
    step_div_sums = [0.0 for _ in range(len(alpha_grid) - 1)]
    total_tokens = 0

    for batch in probe_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            continue

        r_h = r_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
        t_h = t_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]

        for c_start in range(0, n_valid, logit_chunk_size):
            c_end = min(c_start + logit_chunk_size, n_valid)
            z_r = r_head(r_h[c_start:c_end]).float() / eff_temp
            z_t = t_head(t_h[c_start:c_end]).float() / eff_temp
            log_p_sft = F.log_softmax(z_t, dim=-1)

            prev_log_q: torch.Tensor | None = None
            for idx, a in enumerate(alpha_grid):
                log_q = _compute_anchor_log_probs(z_r, z_t, alpha=a, interp_space=interp_space)
                if a < 1.0:
                    kl_to_sft = F.kl_div(log_p_sft, log_q, reduction="none", log_target=True).sum(dim=-1).clamp(min=0.0)
                    d_sft_sums[idx] += float(_psi_damp(kl_to_sft, tau_cap).sum().item())
                if prev_log_q is not None:
                    inc_div = _token_divergence(prev_log_q, log_q, beta=beta)
                    step_div_sums[idx - 1] += float(_psi_damp(inc_div, tau_cap).sum().item())
                prev_log_q = log_q

        total_tokens += n_valid

    denom = max(total_tokens, 1)
    d_grid = [max(s / denom, 0.0) for s in d_sft_sums]
    d_grid[-1] = 0.0  # exact at a = 1.0 (q_1 = p_sft)

    arc_grid = [0.0]
    for s in step_div_sums:
        arc_grid.append(arc_grid[-1] + math.sqrt(2.0 * max(s / denom, 0.0)))

    d_current = d_grid[0]
    arc_total_to_sft = arc_grid[-1]

    # Early completion check: current student already reached target level-set
    if d_current <= float(d_target):
        return {
            "early_stop": True,
            "alpha": 0.0,
            "raw_alpha": 0.0,
            "a_end": 0.0,
            "d_current": float(d_current),
            "d_target": float(d_target),
            "arc_rem": 0.0,
            "arc_total_to_sft": float(arc_total_to_sft),
            "arc_step_raw": 0.0,
            "arc_step_target": 0.0,
            "arc_step_achieved": 0.0,
            "base_arc_step": float(base_arc_step or 0.0),
            "debt_capped": False,
            "clamped": "early_stop",
            "probe_tokens": total_tokens,
        }

    # Solve endpoint a_end where D_t(a_end) = d_target (d_grid decreases from d_grid[0] to 0)
    a_end = 1.0
    arc_rem = arc_total_to_sft
    for k in range(len(alpha_grid) - 1):
        if d_grid[k] >= d_target >= d_grid[k + 1]:
            w = (d_grid[k] - d_target) / max(d_grid[k] - d_grid[k + 1], 1e-12)
            w = min(max(w, 0.0), 1.0)
            a_end = float(alpha_grid[k] + w * (alpha_grid[k + 1] - alpha_grid[k]))
            arc_rem = float(arc_grid[k] + w * (arc_grid[k + 1] - arc_grid[k]))
            break

    if a_end <= 1e-4:
        return {
            "early_stop": True,
            "alpha": 0.0,
            "raw_alpha": 0.0,
            "a_end": float(a_end),
            "d_current": float(d_current),
            "d_target": float(d_target),
            "arc_rem": 0.0,
            "arc_total_to_sft": float(arc_total_to_sft),
            "arc_step_raw": 0.0,
            "arc_step_target": 0.0,
            "arc_step_achieved": 0.0,
            "base_arc_step": float(base_arc_step or 0.0),
            "debt_capped": False,
            "clamped": "early_stop",
            "probe_tokens": total_tokens,
        }

    # Equal arc-length target step with debt cap kappa
    arc_step_raw = arc_rem / float(r_stages)
    if base_arc_step is None or float(base_arc_step) <= 0.0:
        cur_base_arc = arc_step_raw
        arc_step_target = arc_step_raw
        debt_capped = False
    else:
        cur_base_arc = float(base_arc_step)
        cap_val = max(float(debt_cap), 1.0) * cur_base_arc
        debt_capped = arc_step_raw > cap_val
        arc_step_target = min(arc_step_raw, cap_val)

    # Invert L_t(alpha_t) = arc_step_target on monotone arc_grid
    raw_alpha = a_end
    if arc_step_target <= 0.0:
        raw_alpha = 0.0
    elif arc_step_target >= arc_total_to_sft:
        raw_alpha = 1.0
    else:
        for k in range(len(alpha_grid) - 1):
            if arc_grid[k] <= arc_step_target <= arc_grid[k + 1]:
                w = (arc_step_target - arc_grid[k]) / max(arc_grid[k + 1] - arc_grid[k], 1e-12)
                w = min(max(w, 0.0), 1.0)
                raw_alpha = float(alpha_grid[k] + w * (alpha_grid[k + 1] - alpha_grid[k]))
                break

    # Clamp alpha to [min(a_min, a_end), a_max] without overshooting target endpoint a_end
    eff_a_min = min(a_min, a_end)
    if raw_alpha < eff_a_min:
        solved_alpha = eff_a_min
        clamped = "a_end" if a_end < a_min else "min"
    elif raw_alpha > a_max:
        solved_alpha = a_max
        clamped = "max"
    elif raw_alpha > a_end:
        solved_alpha = a_end
        clamped = "a_end"
    else:
        solved_alpha = raw_alpha
        clamped = "none"

    # Evaluate achieved arc-length at final solved_alpha
    arc_step_achieved = arc_step_target
    for k in range(len(alpha_grid) - 1):
        if alpha_grid[k] <= solved_alpha <= alpha_grid[k + 1]:
            w = (solved_alpha - alpha_grid[k]) / max(alpha_grid[k + 1] - alpha_grid[k], 1e-12)
            arc_step_achieved = float(arc_grid[k] + w * (arc_grid[k + 1] - arc_grid[k]))
            break

    return {
        "early_stop": False,
        "alpha": float(solved_alpha),
        "raw_alpha": float(raw_alpha),
        "a_end": float(a_end),
        "d_current": float(d_current),
        "d_target": float(d_target),
        "arc_rem": float(arc_rem),
        "arc_total_to_sft": float(arc_total_to_sft),
        "arc_step_raw": float(arc_step_raw),
        "arc_step_target": float(arc_step_target),
        "arc_step_achieved": float(arc_step_achieved),
        "base_arc_step": float(cur_base_arc),
        "debt_capped": bool(debt_capped),
        "clamped": clamped,
        "probe_tokens": total_tokens,
    }


def _lin_interp(x: float, xs: list[float], ys: list[float]) -> float:
    """Piecewise linear interpolation on non-decreasing `xs` with endpoint clamping."""
    if not xs:
        return 0.0
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    for k in range(len(xs) - 1):
        if xs[k] <= x <= xs[k + 1]:
            span = xs[k + 1] - xs[k]
            if span <= 1e-12:
                return float(ys[k + 1])
            w = (x - xs[k]) / span
            w = min(max(w, 0.0), 1.0)
            return float(ys[k] + w * (ys[k + 1] - ys[k]))
    return float(ys[-1])


@torch.no_grad()
def filter_ood_self_anchor_samples(
    base_model: nn.Module,
    sft_model: nn.Module,
    raw_samples: list[dict[str, Any]],
    collator: Any,
    device: torch.device,
    trim_ratio: float = 0.10,
    batch_size: int = 4,
    temperature: float = 1.0,
    logit_chunk_size: int = 512,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """
    Stage-0 OOD inlier locking for TMSC self-anchor probe:
    Evaluates per-sequence mean forward KL(p_base || p_sft) across `raw_samples`,
    permanently drops the top `trim_ratio` most SFT-divergent sequences (accidental
    target-domain collisions), and returns the locked probe set + exact token-weighted
    teacher drift C_gen^sft.
    """
    if not raw_samples:
        return [], {
            "sft_self_anchor_kl": 0.0,
            "self_anchor_kept_seqs": 0,
            "self_anchor_tokens": 0,
            "self_anchor_trim_cutoff_kl": 0.0,
        }

    base_model.eval()
    sft_model.eval()
    b_backbone, b_head = unwrap_backbone_and_head(base_model)
    t_backbone, t_head = unwrap_backbone_and_head(sft_model)

    eff_temp = temperature if temperature > 0.0 else 1.0
    bs = max(int(batch_size), 1)
    scored: list[tuple[int, int, float]] = []  # (orig_idx, n_tokens, mean_kl)

    for start in range(0, len(raw_samples), bs):
        batch_items = raw_samples[start : start + bs]
        batch = collator(batch_items)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100  # [B, L-1]
        row_counts = valid_mask.sum(dim=1).tolist()
        n_valid = int(sum(row_counts))
        if n_valid == 0:
            continue

        b_h = b_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
        t_h = t_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]

        kl_chunks: list[torch.Tensor] = []
        for c_start in range(0, n_valid, logit_chunk_size):
            c_end = min(c_start + logit_chunk_size, n_valid)
            z_b = b_head(b_h[c_start:c_end]).float() / eff_temp
            z_t = t_head(t_h[c_start:c_end]).float() / eff_temp
            log_p_base = F.log_softmax(z_b, dim=-1)
            log_p_sft = F.log_softmax(z_t, dim=-1)
            kl_tok = F.kl_div(log_p_sft, log_p_base, reduction="none", log_target=True).sum(dim=-1).clamp(min=0.0)
            kl_chunks.append(kl_tok.cpu())

        batch_kl_tok = torch.cat(kl_chunks, dim=0)
        offset = 0
        for local_i, n_i in enumerate(row_counts):
            if n_i <= 0:
                continue
            seq_kl_mean = float(batch_kl_tok[offset : offset + n_i].mean().item())
            scored.append((start + local_i, int(n_i), seq_kl_mean))
            offset += n_i

    if not scored:
        return [], {
            "sft_self_anchor_kl": 0.0,
            "self_anchor_kept_seqs": 0,
            "self_anchor_tokens": 0,
            "self_anchor_trim_cutoff_kl": 0.0,
        }

    scored.sort(key=lambda item: item[2])
    keep_frac = min(max(1.0 - float(trim_ratio), 0.0), 1.0)
    n_keep = max(1, int(round(len(scored) * keep_frac)))
    kept_scored = scored[:n_keep]
    cutoff_kl = float(kept_scored[-1][2])

    total_kept_tokens = sum(n_i for _, n_i, _ in kept_scored)
    weighted_kl_sum = sum(n_i * kl_i for _, n_i, kl_i in kept_scored)
    sft_self_anchor_kl = weighted_kl_sum / max(total_kept_tokens, 1)

    kept_samples: list[dict[str, Any]] = []
    for orig_idx, n_i, kl_i in kept_scored:
        rec = dict(raw_samples[orig_idx])
        rec["sft_kl_base_to_sft"] = float(kl_i)
        rec["valid_tokens"] = int(n_i)
        kept_samples.append(rec)

    return kept_samples, {
        "sft_self_anchor_kl": float(sft_self_anchor_kl),
        "self_anchor_kept_seqs": int(n_keep),
        "self_anchor_tokens": int(total_kept_tokens),
        "self_anchor_trim_cutoff_kl": float(cutoff_kl),
    }


@torch.no_grad()
def calibrate_tmsc_stage0(
    base_model: nn.Module,
    sft_model: nn.Module,
    domain_probe_loader: DataLoader,
    device: torch.device,
    sft_self_anchor_kl: float,
    beta: float = 0.0,
    temperature: float = 1.0,
    logit_chunk_size: int = 512,
    outlier_quantile: float = 0.95,
) -> tuple[dict[str, float], dict[str, Any]]:
    """
    Stage-0 one-time calibration for TMSC:
    1. Computes per-token D_beta(p_sft || p_0) on `domain_probe_loader` and caches
       `p_0` probe hidden states + head parameters on CPU RAM (zero training GPU VRAM)
       for exact origin-referenced divergence increments D_beta(q_alpha || p_0) - D_beta(p_t || p_0).
    2. Sets tail-robust outlier scale tau_dom = max(Q_{outlier_quantile}, 0.5).
    3. Initializes teacher cross-domain susceptibility mu_0 = C_gen^sft / max(D_dom(p_sft || p_0), 1e-6).
    """
    base_model.eval()
    sft_model.eval()

    b_backbone, b_head = unwrap_backbone_and_head(base_model)
    t_backbone, t_head = unwrap_backbone_and_head(sft_model)

    eff_temp = temperature if temperature > 0.0 else 1.0
    q_prob = min(max(float(outlier_quantile), 0.50), 0.999)

    div_chunks: list[torch.Tensor] = []
    base_h_chunks: list[torch.Tensor] = []
    sum_base_nll = 0.0
    sum_sft_nll = 0.0
    total_tokens = 0

    for batch in domain_probe_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100
        valid_targets = shift_labels[valid_mask]
        n_valid = int(valid_targets.numel())
        if n_valid == 0:
            continue

        b_h = b_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
        t_h = t_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
        base_h_chunks.append(b_h.detach().cpu())

        for c_start in range(0, n_valid, logit_chunk_size):
            c_end = min(c_start + logit_chunk_size, n_valid)
            z_b = b_head(b_h[c_start:c_end]).float() / eff_temp
            z_t = t_head(t_h[c_start:c_end]).float() / eff_temp
            y_c = valid_targets[c_start:c_end]

            log_p_base = F.log_softmax(z_b, dim=-1)
            log_p_sft = F.log_softmax(z_t, dim=-1)

            tok_div = compute_token_divergence_beta(log_p=log_p_base, log_q=log_p_sft, beta=beta)
            div_chunks.append(tok_div.cpu())
            sum_base_nll += float(F.nll_loss(log_p_base, y_c, reduction="sum").item())
            sum_sft_nll += float(F.nll_loss(log_p_sft, y_c, reduction="sum").item())

        total_tokens += n_valid

    b_bias = getattr(b_head, "bias", None)
    base_probe_cache: dict[str, Any] = {
        "hidden": torch.cat(base_h_chunks, dim=0) if base_h_chunks else None,
        "head_weight": b_head.weight.detach().cpu().clone(),
        "head_bias": b_bias.detach().cpu().clone() if b_bias is not None else None,
    }

    if not div_chunks:
        return (
            {
                "tau_dom": 0.5,
                "d_dom_sft_beta": 0.0,
                "base_dom_nll": 0.0,
                "sft_dom_nll": 0.0,
                "mu_0": float(sft_self_anchor_kl) / 1e-6,
            },
            base_probe_cache,
        )

    all_tok_div = torch.cat(div_chunks, dim=0)
    tau_dom = max(float(torch.quantile(all_tok_div, q_prob).item()), 0.5)
    d_dom_sft = float(all_tok_div.mean().item())
    mu_0 = float(sft_self_anchor_kl) / max(d_dom_sft, 1e-6)
    denom = max(total_tokens, 1)

    return (
        {
            "tau_dom": float(tau_dom),
            "d_dom_sft_beta": float(d_dom_sft),
            "base_dom_nll": float(sum_base_nll / denom),
            "sft_dom_nll": float(sum_sft_nll / denom),
            "mu_0": float(mu_0),
        },
        base_probe_cache,
    )


@torch.no_grad()
def solve_stage_alpha_tmsc(
    ref_model: nn.Module,
    sft_model: nn.Module,
    probe_loader: DataLoader,
    device: torch.device,
    remaining_stages: int,
    mu_bar: float,
    tau_dom: float,
    base_probe_cache: dict[str, Any] | None = None,
    one_minus_cum_eta: float = 1.0,
    delta_eta0: float | None = None,
    base_step_div0: float | None = None,
    alpha_min: float = 0.02,
    alpha_max: float = 0.98,
    grid_size: int = 32,
    beta: float = 0.0,
    temperature: float = 1.0,
    interp_space: str = "logit",
    logit_chunk_size: int = 512,
    surplus_eps: float = 1e-3,
    debt_cap: float = 1.5,
    lr_scale_min: float = 0.25,
    step_scale_min: float = 1.0,
    pacing_mode: str = "geometric",
) -> dict[str, Any]:
    """
    Thermodynamic Marginal-Surplus Continuation (TMSC) single-pass stage solver:
    1. Evaluates origin-consistent prospective net continual-learning surplus:
           S_t(alpha) = [L_dom(p_t) - L_dom(q_alpha)] - mu_bar * max(0, D_beta(q_alpha || p_0) - D_beta(p_t || p_0))
       on a hybrid grid 0 = a_0 < ... < a_G = 1, eliminating the (2t + 1) chord-vs-step distortion.
    2. Locates equilibrium peak alpha_eq_peak = argmax S_t(alpha) with 3-point parabolic refinement
       and extracts the parsimonious eps-optimal equilibrium alpha_eq = min{a: S_t(a) >= S_max - surplus_eps}.
    3. Triggers natural early stopping when max S_t <= surplus_eps or alpha_eq_peak <= 1e-4.
    4. Paces along the multiplicative anchored continuation curve:
       - 'geometric' (default): alpha_t = 1 - (1 - alpha_eq)^(1 / remaining_stages), matching
         (1 - eta_{t+1}) = (1 - eta_t)(1 - alpha_t) without early crawling or late cliff-jumping.
       - 'linear': legacy uniform-eta pacing alpha_t = alpha_eq / remaining_stages.
    5. Computes Fisher-Rao stage step budget scale sqrt(D_beta(q_{alpha_t} || p_t) / D_step_0)
       to prevent null-space AdamW over-diffusion in small-step stages while preserving bf16 sparsity.
    """
    ref_model.eval()
    sft_model.eval()

    a_min = max(float(alpha_min), 1e-4)
    a_max = min(max(float(alpha_max), a_min), 1.0)
    r_stages = max(int(remaining_stages), 1)
    rem_weight = max(float(one_minus_cum_eta), 1e-6)

    # 1. Hybrid grid on [0.0, 1.0]
    n_total = max(int(grid_size), 8)
    n_log = max(n_total // 2, 3)
    n_lin = max(n_total - n_log, 3)
    lo_log_val = max(a_min, 1e-3)
    if lo_log_val < 0.25:
        log_lo, log_hi = math.log(lo_log_val), math.log(0.25)
        log_pts = [math.exp(log_lo + (log_hi - log_lo) * i / (n_log - 1)) for i in range(n_log)]
    else:
        log_pts = [lo_log_val]
    lin_pts = [0.25 + (1.0 - 0.25) * i / (n_lin - 1) for i in range(n_lin)]
    alpha_grid = sorted(
        set([0.0, a_min, a_max, 1.0] + [round(min(max(x, 0.0), 1.0), 6) for x in log_pts + lin_pts])
    )
    g_len = len(alpha_grid)

    r_backbone, r_head = unwrap_backbone_and_head(ref_model)
    t_backbone, t_head = unwrap_backbone_and_head(sft_model)

    b_hidden_cpu: torch.Tensor | None = None
    b_w_gpu: torch.Tensor | None = None
    b_b_gpu: torch.Tensor | None = None
    if base_probe_cache is not None and base_probe_cache.get("hidden") is not None:
        b_hidden_cpu = base_probe_cache["hidden"]
        b_w_gpu = base_probe_cache["head_weight"].to(device=device, non_blocking=True)
        if base_probe_cache.get("head_bias") is not None:
            b_b_gpu = base_probe_cache["head_bias"].to(device=device, non_blocking=True)

    eff_temp = temperature if temperature > 0.0 else 1.0
    nll_sums = [0.0 for _ in range(g_len)]
    base_div_sums = [0.0 for _ in range(g_len)]
    step_div_sums = [0.0 for _ in range(g_len)]
    total_tokens = 0

    # 2. Single-pass chunk accumulation
    try:
        for batch in probe_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            shift_labels = labels[:, 1:]
            valid_mask = shift_labels != -100
            valid_targets = shift_labels[valid_mask]
            n_valid = int(valid_targets.numel())
            if n_valid == 0:
                continue

            r_h = r_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
            t_h = t_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]

            for c_start in range(0, n_valid, logit_chunk_size):
                c_end = min(c_start + logit_chunk_size, n_valid)
                z_r = r_head(r_h[c_start:c_end]).float() / eff_temp
                z_t = t_head(t_h[c_start:c_end]).float() / eff_temp
                y_c = valid_targets[c_start:c_end]

                log_p_r = F.log_softmax(z_r, dim=-1)
                if b_hidden_cpu is not None and b_w_gpu is not None:
                    b_h_c = b_hidden_cpu[total_tokens + c_start : total_tokens + c_end].to(
                        device=device, dtype=b_w_gpu.dtype, non_blocking=True
                    )
                    z_b = F.linear(b_h_c, b_w_gpu, b_b_gpu).float() / eff_temp
                    log_p_base = F.log_softmax(z_b, dim=-1)
                else:
                    log_p_base = log_p_r

                nll_sums[0] += float(F.nll_loss(log_p_r, y_c, reduction="sum").item())
                base_div_sums[0] += float(
                    compute_token_divergence_beta(log_p=log_p_base, log_q=log_p_r, beta=beta).sum().item()
                )

                for k in range(1, g_len):
                    a = alpha_grid[k]
                    log_q = _compute_anchor_log_probs(z_r, z_t, alpha=a, interp_space=interp_space)
                    nll_sums[k] += float(F.nll_loss(log_q, y_c, reduction="sum").item())
                    base_div_sums[k] += float(
                        compute_token_divergence_beta(log_p=log_p_base, log_q=log_q, beta=beta).sum().item()
                    )
                    step_div_sums[k] += float(
                        compute_token_divergence_beta(log_p=log_p_r, log_q=log_q, beta=beta).sum().item()
                    )

            total_tokens += n_valid
    finally:
        del b_w_gpu, b_b_gpu, r_w_gpu, r_b_gpu, t_w_gpu, t_b_gpu, cached_r_h, cached_t_h

    # 3. Curve reconstruction (origin-consistent general drift prediction)
    denom = max(total_tokens, 1)
    nll_grid = [s / denom for s in nll_sums]
    base_div_grid = [max(s / denom, 0.0) for s in base_div_sums]
    step_div_grid = [max(s / denom, 0.0) for s in step_div_sums]
    d_pt_0 = base_div_grid[0]
    surplus_grid = [
        (nll_grid[0] - nll_grid[k]) - float(mu_bar) * max(0.0, base_div_grid[k] - d_pt_0)
        for k in range(g_len)
    ]

    # 4. Equilibrium horizon alpha_eq_peak + 3-point parabolic refinement + parsimonious eps-equilibrium
    k_best = max(range(g_len), key=lambda k: surplus_grid[k])
    max_surplus = float(surplus_grid[k_best])
    alpha_eq_peak = float(alpha_grid[k_best])

    if 0 < k_best < g_len - 1:
        x0, x1, x2 = alpha_grid[k_best - 1], alpha_grid[k_best], alpha_grid[k_best + 1]
        y0, y1, y2 = surplus_grid[k_best - 1], surplus_grid[k_best], surplus_grid[k_best + 1]
        d01 = x0 - x1
        d02 = x0 - x2
        d12 = x1 - x2
        if abs(d01 * d02 * d12) > 1e-18:
            a_coef = (y0 / (d01 * d02)) - (y1 / (d01 * d12)) + (y2 / (d02 * d12))
            b_coef = (
                -y0 * (x1 + x2) / (d01 * d02)
                + y1 * (x0 + x2) / (d01 * d12)
                - y2 * (x0 + x1) / (d02 * d12)
            )
            c_coef = (
                y0 * x1 * x2 / (d01 * d02)
                - y1 * x0 * x2 / (d01 * d12)
                + y2 * x0 * x1 / (d02 * d12)
            )
            if a_coef < -1e-12:
                x_v = -b_coef / (2.0 * a_coef)
                x_v = min(max(x_v, x0), x2)
                y_v = a_coef * x_v * x_v + b_coef * x_v + c_coef
                if y_v >= max_surplus:
                    alpha_eq_peak = float(x_v)
                    max_surplus = float(y_v)

    # 5. Natural early stopping
    if max_surplus <= float(surplus_eps) or alpha_eq_peak <= 1e-4:
        return {
            "should_stop": True,
            "alpha": 0.0,
            "raw_alpha": 0.0,
            "lr_scale": 0.0,
            "step_scale": 0.0,
            "step_div0": float(base_step_div0 or 0.0),
            "delta_eta0": float(delta_eta0 or 0.0),
            "alpha_eq": float(alpha_eq_peak),
            "alpha_eq_peak": float(alpha_eq_peak),
            "max_surplus": float(max_surplus),
            "d_pt_0": float(d_pt_0),
            "achieved_delta_eta": 0.0,
            "achieved_div": 0.0,
            "achieved_base_div_delta": 0.0,
            "debt_capped": False,
            "clamped": "early_stop",
            "probe_tokens": total_tokens,
        }

    # Parsimonious eps-optimal equilibrium: smallest alpha <= alpha_eq_peak achieving >= max_surplus - surplus_eps
    alpha_eq = alpha_eq_peak
    if float(surplus_eps) > 0.0:
        target_s = max_surplus - float(surplus_eps)
        prefix_pts = [(alpha_grid[k], surplus_grid[k]) for k in range(g_len) if alpha_grid[k] < alpha_eq_peak]
        prefix_pts.append((alpha_eq_peak, max_surplus))
        for k in range(len(prefix_pts) - 1):
            x_lo, y_lo = prefix_pts[k]
            x_hi, y_hi = prefix_pts[k + 1]
            if y_hi >= target_s:
                if y_lo >= target_s:
                    alpha_eq = float(x_lo)
                else:
                    w = (target_s - y_lo) / max(y_hi - y_lo, 1e-12)
                    w = min(max(w, 0.0), 1.0)
                    alpha_eq = float(x_lo + w * (x_hi - x_lo))
                break
        alpha_eq = min(max(alpha_eq, 1e-4), alpha_eq_peak)

    # 6. Continuation pacing (geometric multiplicative contraction vs legacy linear) + global-step debt cap
    if pacing_mode == "geometric":
        eff_eq = min(max(alpha_eq, 0.0), 1.0 - 1e-4)
        raw_alpha = 1.0 - (1.0 - eff_eq) ** (1.0 / float(r_stages))
    elif pacing_mode == "linear":
        raw_alpha = alpha_eq / float(r_stages)
    else:
        raise ValueError(f"Unsupported tmsc pacing_mode: {pacing_mode}")

    raw_delta_eta = rem_weight * raw_alpha
    if delta_eta0 is None or float(delta_eta0) <= 0.0:
        eff_delta_eta0 = raw_delta_eta
        target_delta_eta = raw_delta_eta
        debt_capped = False
    else:
        eff_delta_eta0 = float(delta_eta0)
        cap_val = max(float(debt_cap), 1.0) * eff_delta_eta0
        debt_capped = raw_delta_eta > cap_val
        target_delta_eta = min(raw_delta_eta, cap_val)

    capped_alpha = target_delta_eta / rem_weight if debt_capped else raw_alpha
    eff_a_min = min(a_min, alpha_eq)
    if capped_alpha < eff_a_min:
        solved_alpha = eff_a_min
        clamped = "alpha_eq" if alpha_eq < a_min else "min"
    elif capped_alpha > a_max:
        solved_alpha = a_max
        clamped = "max"
    elif capped_alpha > alpha_eq:
        solved_alpha = alpha_eq
        clamped = "alpha_eq"
    else:
        solved_alpha = capped_alpha
        clamped = "none"

    achieved_delta_eta = rem_weight * solved_alpha
    achieved_div = _lin_interp(solved_alpha, alpha_grid, step_div_grid)
    achieved_base_div_delta = max(0.0, _lin_interp(solved_alpha, alpha_grid, base_div_grid) - d_pt_0)

    eff_lr_min = min(max(float(lr_scale_min), 1e-3), 1.0)
    if eff_lr_min >= 1.0:
        lr_scale = 1.0
    else:
        lr_scale = min(1.0, max(eff_lr_min, achieved_delta_eta / max(eff_delta_eta0, 1e-8)))

    eff_step_div0 = achieved_div if (base_step_div0 is None or float(base_step_div0) <= 0.0) else float(base_step_div0)
    eff_step_min = min(max(float(step_scale_min), 1e-3), 1.0)
    if eff_step_min >= 1.0:
        step_scale = 1.0
    else:
        step_scale = min(1.0, max(eff_step_min, math.sqrt(max(achieved_div, 0.0) / max(eff_step_div0, 1e-8))))

    return {
        "should_stop": False,
        "alpha": float(solved_alpha),
        "raw_alpha": float(raw_alpha),
        "lr_scale": float(lr_scale),
        "step_scale": float(step_scale),
        "step_div0": float(eff_step_div0),
        "delta_eta0": float(eff_delta_eta0),
        "alpha_eq": float(alpha_eq),
        "alpha_eq_peak": float(alpha_eq_peak),
        "max_surplus": float(max_surplus),
        "d_pt_0": float(d_pt_0),
        "achieved_delta_eta": float(achieved_delta_eta),
        "achieved_div": float(achieved_div),
        "achieved_base_div_delta": float(achieved_base_div_delta),
        "debt_capped": bool(debt_capped),
        "clamped": clamped,
        "probe_tokens": total_tokens,
    }
