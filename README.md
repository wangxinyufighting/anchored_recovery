# anchored_recovery

Anchored Recovery (**TMSC v5**: Thermodynamic Multi-Stage Continuation + Self-Anchor Regularization + optional FP32 Late-Stage Refinement) for recovering catastrophic forgetting after domain SFT **without any general replay data**.

## Current SOTA Configuration & Tags

- **GitHub Branch**: `loss_dynamic_alpha_v4` (archived snapshot branch: `sota_20261212`)
- **GitHub SOTA Tags**:
  - `sota-20261212_1450-tmsc_v5` — Phase 1 (`bf16`) TMSC v5 SOTA (`stage_8` best balanced)
  - `sota-20261212_2303-tmsc_v5_fp32_s10` — Phase 2 (`fp32` continuation) `stage_9 / stage_10`
  - `sota-20261214-tmsc_v5_s11_full11` — Full 11-benchmark verified SOTA (`stage_8 / stage_9 / stage_11`) + Quadrant 1–4 baselines + extended 9-benchmark general suite + TCM-SD clinical evaluation
- **Exact SOTA Launch Scripts**:
  - Phase 1 (Balanced SOTA, `bf16` + 8-bit Adam): [`run_tmsc_v5_sota.sh`](./run_tmsc_v5_sota.sh)
  - Phase 2 (High-Domain SOTA, `fp32` student continuation from `stage_8` with `ds_zero2.json`): [`run_tmsc_v5_cont_fp32_sota.sh`](./run_tmsc_v5_cont_fp32_sota.sh)

### Verified SOTA Results (`Qwen2.5-3B-Instruct -> iGSM`, 11 Benchmarks)

> `Gen-7` = mean of 7 orthogonal high-forgetting general benchmarks (`MMLU-Pro, Countdown, MATH-500, BBH, HumanEval, IFEval, ARC-C`). `Gen-9` additionally includes `TruthfulQA` and `BFCL v3 AST`.

| Model / Checkpoint | iGSM (Domain) | MMLU-Pro | Countdown | MATH-500 | BBH | HumanEval | IFEval | ARC-C | BFCL v3 | **Gen-7 Mean** | **Gen-9 Mean** | OOD `gKL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`Qwen2.5-3B-Instruct`) | 0.2080 | 0.4230 | 0.3350 | 0.6800 | 0.5198 | 0.7317 | 0.6063 | 0.8430 | 0.8355 | **0.5913** | **0.6162** | 0.0000 |
| SFT Teacher (`1e-6_6250`) | **0.9960** | 0.3010 | 0.0030 | 0.2680 | 0.3654 | 0.6098 | 0.5582 | 0.7910 | 0.8242 | 0.4138 | 0.4742 | 3.6150 |
| **TMSC v5 `stage_8` (bf16, Balanced SOTA)** | 0.9360 | **0.4270** | **0.3580** | **0.6380** | 0.4963 | 0.7195 | 0.6063 | **0.8456** | **0.8298** | **0.5844** (98.8%) | **0.6109** (99.1%) | 0.2023 |
| **TMSC v5 `stage_9` (fp32)** | 0.9500 | 0.4120 | 0.3360 | 0.6280 | **0.5210** | 0.7073 | **0.6081** | 0.8447 | 0.8258 | **0.5796** (98.0%) | **0.6055** (98.3%) | **0.1785** |
| **TMSC v5 `stage_11` (fp32, Domain SOTA)** | **0.9840** | 0.4010 | 0.2860 | 0.6100 | 0.4975 | **0.7622** | 0.5767 | 0.8242 | 0.8169 | **0.5654** (95.6%) | **0.5931** (96.3%) | 0.2066 |

## Quick Start

```bash
# Phase 1: TMSC v5 (bf16, 10 stages x 4 epochs, geometric pacing, self-anchor reg=0.5)
bash run_tmsc_v5_sota.sh

# Phase 2: Optional FP32 late-stage continuation from stage_8 (for 95% -> 98.4% domain)
bash run_tmsc_v5_cont_fp32_sota.sh
```


