from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from losses import _compute_anchor_log_probs, compute_token_alpha, unwrap_backbone_and_head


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
    temperature: float = 1.0,
    interp_space: str = "logit",
    logit_chunk_size: int = 512,
    token_alpha_mode: str = "fixed",
    token_alpha_min: float = 0.05,
    token_alpha_max: float = 0.90,
    token_alpha_tau: float = 0.15,
    token_kl_delta: float = 0.10,
) -> dict[str, float]:
    """
    Evaluates exact Table-4 stage diagnostics on a fixed subset of target-domain samples:
    - eps_t:   E[ KL(q^{(t)} || p_{t+1}) ]  (projection error to current stage anchor)
    - U_t:     E[ TV(p_{t+1}, p_t) ]        (realized stage update in TV distance)
    - D_next:  E[ KL(p_{t+1} || p_sft) ]    (remaining KL distance to SFT endpoint)
    - nll_dom: E[ -log p_{t+1}(y | h) ]     (target-domain token NLL)
    - mean_alpha_t: E[ alpha_t(h) ]         (effective mean token anchor weight)
    """
    student_model.eval()
    ref_model.eval()
    sft_model.eval()

    s_backbone, s_head = unwrap_backbone_and_head(student_model)
    r_backbone, r_head = unwrap_backbone_and_head(ref_model)
    t_backbone, t_head = unwrap_backbone_and_head(sft_model)

    eff_temp = temperature if temperature > 0.0 else 1.0
    sum_eps = 0.0
    sum_tv = 0.0
    sum_d_sft = 0.0
    sum_nll = 0.0
    sum_alpha = 0.0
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
        r_h = r_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]
        t_h = t_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1][valid_mask]

        for c_start in range(0, n_valid, logit_chunk_size):
            c_end = min(c_start + logit_chunk_size, n_valid)
            z_s = s_head(s_h[c_start:c_end]).float() / eff_temp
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

        total_tokens += n_valid

    denom = max(total_tokens, 1)
    return {
        "domain_eps_kl_q_to_p": sum_eps / denom,
        "domain_U_tv_update": sum_tv / denom,
        "domain_D_kl_p_to_sft": sum_d_sft / denom,
        "domain_nll": sum_nll / denom,
        "domain_mean_alpha_t": sum_alpha / denom,
        "domain_probe_tokens": total_tokens,
    }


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
