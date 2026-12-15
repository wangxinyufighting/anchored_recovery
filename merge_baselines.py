import argparse
import json
import math
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def load_safetensors_dir(model_dir: Path) -> tuple[dict[str, torch.Tensor], list[Path]]:
    shard_files = sorted(model_dir.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    state: dict[str, torch.Tensor] = {}
    for sf in shard_files:
        state.update(load_file(str(sf), device="cpu"))
    return state, shard_files


def copy_metadata_files(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name != "model.safetensors.index.json":
            shutil.copy2(item, dst_dir / item.name)


def merge_tensor_slerp(w0: torch.Tensor, w1: torch.Tensor, lam: float, eps: float = 1e-6) -> torch.Tensor:
    if w0.ndim < 2 or lam <= 0.0 or lam >= 1.0:
        return (1.0 - lam) * w0 + lam * w1
    v0 = w0.reshape(-1)
    v1 = w1.reshape(-1)
    n0 = torch.linalg.norm(v0)
    n1 = torch.linalg.norm(v1)
    if n0.item() < eps or n1.item() < eps:
        return (1.0 - lam) * w0 + lam * w1
    u0 = v0 / n0
    u1 = v1 / n1
    dot = torch.clamp(torch.dot(u0, u1), -1.0, 1.0).item()
    omega = math.acos(dot)
    sin_omega = math.sin(omega)
    if abs(sin_omega) < 1e-4:
        return (1.0 - lam) * w0 + lam * w1
    c0 = math.sin((1.0 - lam) * omega) / sin_omega
    c1 = math.sin(lam * omega) / sin_omega
    out_norm = (1.0 - lam) * n0 + lam * n1
    merged = (c0 * u0 + c1 * u1) * out_norm
    return merged.reshape_as(w0)


def merge_tensor_ties_single(w0: torch.Tensor, w1: torch.Tensor, lam: float, density: float) -> torch.Tensor:
    delta = w1 - w0
    if w0.ndim < 2 or density >= 1.0:
        return w0 + lam * delta
    if density <= 0.0:
        return w0.clone()
    flat_abs = delta.abs().reshape(-1)
    n = flat_abs.numel()
    k_drop = max(0, min(n - 1, int(round(n * (1.0 - density)))))
    if k_drop == 0:
        return w0 + lam * delta
    # kthvalue uses 1-based indexing
    thresh = torch.kthvalue(flat_abs, k_drop).values
    mask = (delta.abs() > thresh).to(delta.dtype)
    return w0 + lam * (delta * mask)


def merge_tensor_dare_linear(
    w0: torch.Tensor,
    w1: torch.Tensor,
    lam: float,
    drop_rate: float,
    gen: torch.Generator,
) -> torch.Tensor:
    delta = w1 - w0
    if w0.ndim < 2 or drop_rate <= 0.0:
        return w0 + lam * delta
    keep_prob = max(1.0 - drop_rate, 1e-6)
    mask = (torch.rand(delta.shape, generator=gen, dtype=torch.float32) < keep_prob).to(delta.dtype)
    scaled_delta = (delta * mask) / keep_prob
    return w0 + lam * scaled_delta


def merge_tensor_fapm(
    w0: torch.Tensor,
    w1: torch.Tensor,
    lam: float,
    sparsity: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    FAPM: Forgetting-Aware Pruning Metric (Huang et al., EMNLP 2025, arXiv:2509.08255).
    Eq. (1): S_i = |Delta W_i| - mean(|W_base|) * |Delta W_i| / (|W_base,i| + eps).
    Retains top-(1 - sparsity) entries per 2D weight matrix: W_final = W_base + lam * (Delta W * M).
    """
    delta = w1 - w0
    if w0.ndim < 2 or sparsity <= 0.0:
        return w0 + lam * delta
    if sparsity >= 1.0:
        return w0.clone()
    abs_delta = delta.abs()
    abs_w0 = w0.abs()
    w0_avg = abs_w0.mean()
    scores = abs_delta - w0_avg * (abs_delta / (abs_w0 + eps))
    flat_scores = scores.reshape(-1)
    n = flat_scores.numel()
    k_drop = max(1, min(n - 1, int(round(n * sparsity))))
    thresh = torch.kthvalue(flat_scores, k_drop).values
    mask = (scores > thresh).to(delta.dtype)
    return w0 + lam * (delta * mask)


def _donoho_gavish_omega(beta: float) -> float:
    """Optimal hard singular-value threshold constant omega(beta) for unknown noise (Gavish & Donoho, 2014)."""
    return 0.56 * (beta**3) - 0.95 * (beta**2) + 1.82 * beta + 1.43


def merge_tensor_dg_hard(
    w0: torch.Tensor,
    w1: torch.Tensor,
    lam: float,
    dg_scale: float = 1.0,
) -> tuple[torch.Tensor, int, int]:
    """
    Spectral Unforgetting / DG-Hard (Abro & Tahir, arXiv:2605.20296, May 2026).
    Closed-form SVD hard thresholding of Delta W = W_sft - W_base at tau = dg_scale * omega(beta) * median(S).
    """
    delta = w1 - w0
    if delta.ndim != 2 or min(delta.shape) == 0:
        return w0 + lam * delta, 0, 0
    m, n = delta.shape
    transposed = False
    mat = delta
    if m < n:
        mat = delta.T
        m, n = mat.shape
        transposed = True
    beta = n / float(m)

    # Exact thin SVD; use Gram right-subspace projection for very tall matrices (e.g., vocab embeddings)
    if m > 4 * n and n <= 4096:
        gram = mat.T @ mat
        eigvals, V = torch.linalg.eigh(gram)
        S = torch.sqrt(torch.clamp(eigvals, min=0.0)).flip(0)
        V = V.flip(1)
        median_s = float(torch.median(S).item())
        tau = dg_scale * _donoho_gavish_omega(beta) * median_s
        keep = S > tau
        kept_rank = int(keep.sum().item())
        if kept_rank == 0:
            delta_filt = torch.zeros_like(mat)
        elif kept_rank == n:
            delta_filt = mat
        else:
            V_k = V[:, keep]
            delta_filt = (mat @ V_k) @ V_k.T
    else:
        U, S, Vh = torch.linalg.svd(mat, full_matrices=False)
        median_s = float(torch.median(S).item())
        tau = dg_scale * _donoho_gavish_omega(beta) * median_s
        keep = S > tau
        kept_rank = int(keep.sum().item())
        if kept_rank == 0:
            delta_filt = torch.zeros_like(mat)
        elif kept_rank == S.numel():
            delta_filt = mat
        else:
            delta_filt = (U[:, keep] * S[keep]) @ Vh[keep, :]

    if transposed:
        delta_filt = delta_filt.T
    return w0 + lam * delta_filt, kept_rank, n


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Post-Hoc Parameter-Space Merging & Recovery Baselines (Linear/SLERP/TIES/DARE/FAPM/DG-Hard)"
    )
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--sft_model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=["linear", "slerp", "ties", "dare_linear", "fapm", "dg_hard"],
    )
    parser.add_argument("--lam", type=float, default=1.0, help="SFT merge/delta scale coefficient lambda")
    parser.add_argument("--density", type=float, default=0.5, help="Kept top-k density for TIES")
    parser.add_argument("--drop_rate", type=float, default=0.5, help="Random drop rate p for DARE")
    parser.add_argument("--sparsity", type=float, default=0.9, help="Task-vector pruning sparsity for FAPM (EMNLP 2025)")
    parser.add_argument(
        "--dg_scale",
        type=float,
        default=1.0,
        help="Threshold multiplier c for DG-Hard Spectral Unforgetting (1.0 = exact Donoho-Gavish)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args()

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    save_dtype = dtype_map[args.save_dtype]

    base_dir = Path(args.base_model_path)
    sft_dir = Path(args.sft_model_path)
    out_dir = Path(args.output_dir)

    base_sd, _ = load_safetensors_dir(base_dir)
    sft_sd, _ = load_safetensors_dir(sft_dir)

    gen = torch.Generator()
    gen.manual_seed(args.seed)

    merged_sd: dict[str, torch.Tensor] = {}
    l2_sq = 0.0
    base_sq = 0.0
    dg_kept_total = 0
    dg_rank_total = 0

    for k in sorted(base_sd.keys()):
        if k not in sft_sd or base_sd[k].shape != sft_sd[k].shape:
            merged_sd[k] = base_sd[k].to(save_dtype)
            continue
        w0 = base_sd[k].float()
        w1 = sft_sd[k].float()
        if args.method == "linear":
            wm = (1.0 - args.lam) * w0 + args.lam * w1
        elif args.method == "slerp":
            wm = merge_tensor_slerp(w0, w1, args.lam)
        elif args.method == "ties":
            wm = merge_tensor_ties_single(w0, w1, args.lam, args.density)
        elif args.method == "dare_linear":
            wm = merge_tensor_dare_linear(w0, w1, args.lam, args.drop_rate, gen)
        elif args.method == "fapm":
            wm = merge_tensor_fapm(w0, w1, args.lam, args.sparsity)
        elif args.method == "dg_hard":
            wm, kr, tr = merge_tensor_dg_hard(w0, w1, args.lam, args.dg_scale)
            dg_kept_total += kr
            dg_rank_total += tr
        else:
            raise ValueError(f"Unsupported method: {args.method}")

        diff = wm - w0
        l2_sq += float((diff * diff).sum().item())
        base_sq += float((w0 * w0).sum().item())
        merged_sd[k] = wm.to(save_dtype).contiguous()

    copy_metadata_files(base_dir, out_dir)
    # Ensure config.json reflects save_dtype cleanly
    cfg_path = out_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if "dtype" in cfg:
            cfg["dtype"] = args.save_dtype
        if "torch_dtype" in cfg or "dtype" not in cfg:
            cfg["torch_dtype"] = args.save_dtype
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    save_file(merged_sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    l2 = math.sqrt(l2_sq)
    rel_l2 = l2 / max(math.sqrt(base_sq), 1e-12)
    info = {
        "method": args.method,
        "lam": args.lam,
        "density": args.density if args.method == "ties" else None,
        "drop_rate": args.drop_rate if args.method == "dare_linear" else None,
        "sparsity": args.sparsity if args.method == "fapm" else None,
        "dg_scale": args.dg_scale if args.method == "dg_hard" else None,
        "dg_kept_rank_ratio": (dg_kept_total / max(dg_rank_total, 1)) if args.method == "dg_hard" else None,
        "seed": args.seed,
        "param_l2_diff_global": l2,
        "param_rel_drift_global": rel_l2,
        "output_dir": str(out_dir),
    }
    print(f"[Merge Done] {json.dumps(info)}")


if __name__ == "__main__":
    main()
