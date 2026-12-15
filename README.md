# SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language Models

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

Pre-calibrated alignment checkpoint (`.pt`) and overview for **SinkLoop**.

> **Release Note**: This repository currently hosts the flagship pre-calibrated SinkLoop alignment checkpoint (`calibration/Ouro-2.6B-Thinking.pt`) and method overview. Additional model checkpoints, full benchmark logs, and Triton kernel source code will be released upon publication.

<p align="center">
  <img src="assets/architecture.svg" alt="SinkLoop Overview" width="100%"/>
</p>

## Overview

Recurrent-depth (looped) language models such as **Ouro** ($R=4$) and **Huginn** ($R=16$) reuse one transformer block across $R$ loops, multiplying both prefill FLOPs and prefix KV cache memory by $R\times$. Naively reusing shallow-loop KV in deeper loops fails not merely from missing evidence, but because global KV alignment **displaces the first-position attention sink** (draining position 0 mass by $21\times$, from `0.555` to `0.026`, and spilling $400\times$ onto positions `1–3`).

**SinkLoop** solves this training-free in four steps:
1. **Shallow Prefill**: Run only the shallow loop(s) ($u \le \bar{u}$) over the long context (`u=0` on Ouro, `u=3` on Huginn).
2. **Initial-Position Sink Pinning**: Pin the first four positions ($\mathcal{P}=\{0,1,2,3\}$, `<0.05%` of an 8K context) at full depth.
3. **Zero-Materialization Pre-RoPE Alignment**: Represent all remaining deep background KV virtually via a per-head pre-RoPE scale-and-shift ($\hat{\mathbf{k}}_t^{(v)} = \alpha \mathbf{k}_t^{(\bar{u})} + \mathbf{R}_t \mathbf{b}$, $\hat{\mathbf{v}}_t^{(v)} = \beta \mathbf{v}_t^{(\bar{u})} + \mathbf{d}$) applied inside a fused **three-block Triton kernel**—never writing deep background KV to memory.
4. **Demand-Driven Lazy Deepening**: Deepen only the top-10% evidence tokens attended to by the question at the shallow loop.

---

## Key Results

### Free-Generation Quality & Prefix Savings (Single A800-40GB, BF16)

| Method | Prefix KV Saved | Prefill FLOPs Saved | LongBench 300 F1 (Ouro-1.4B / 2.6B / Think / Huginn) | RULER VT Ouro-2.6B (4K / 8K / 16K) |
|---|---:|---:|---|---|
| **Full** | 0% | 0% | 0.169 / 0.315 / 0.416 / 0.148 | 51.5% / 42.0% / 42.0% |
| Shallow copy ($u^*$) | 50.0% | 50.0% | 0.102 / 0.280 / 0.375 / 0.146 | 39.0% / 24.5% / 19.5% |
| FlashLoop-norm (10%) | 45.0% | 44.8% | 0.097 / 0.284 / 0.377 / 0.157 | 36.0% / 33.0% / 34.0% |
| ResidualQuant (INT2) | 60.9% | 0% | — / 0.221 / — / — | — |
| LLA ($r=1$) | 75.0% | 0% | — / 0.232 / — / — | — |
| **SinkLoop (ours)** | **67.5%** | **67.1%** | **0.178 / 0.308 / 0.392 / 0.158** | **48.5% / 47.0% / 36.5%** |

### Concurrent Batched Serving Capacity & Peak Decode Throughput (A800-40GB)

| Workload | Max Batch (`Full` / `Copy` / **`SinkLoop`**) | Peak Decode Throughput (`Full` / `Copy` / **`SinkLoop`**) | Gain vs. Copy |
|---|---:|---:|---:|
| Ouro-2.6B-Thinking · 3.5K | 6 / 12 / **19** | 32.9 / 58.1 / **98.1 tok/s** | **+68.7%** (`3.0×` Full) |
| Ouro-2.6B-Thinking · 8K | 2 / 5 / **8** | 9.7 / 24.5 / **40.4 tok/s** | **+64.7%** (`4.1×` Full) |
| Huginn-3.5B · 3.5K | 5 / 14 / **14** | 58.9 / 120.2 / **94.4 tok/s** (post-RoPE: 118.3) | +10.5% VT @4K |

---

## Pre-Calibrated Checkpoint (`calibration/`)

SinkLoop is **training-free** and modifies no base model weights. Calibration is fitted once on 12 out-of-domain WikiText-2 passages (384 tokens each):

| Checkpoint File | Base Model | Highlights | Size |
|---|---|---|---:|
| `calibration/Ouro-2.6B-Thinking.pt` | `Ouro-2.6B-Thinking` ($R=4, \bar{u}=0$) | Lowest KL (`0.0454`), highest LongBench F1 (`0.392`), up to `4.1×` Full throughput | 7.4 MB |

### Integrity Verification & Loading

Verify SHA-256 checksum:
```bash
cd calibration && shasum -a 256 -c SHA256SUMS
```

Load the calibration bank safely with PyTorch (`weights_only=True`):
```python
import torch

bank, _, _ = torch.load("calibration/Ouro-2.6B-Thinking.pt", weights_only=True)
# Keys: (target_loop, layer_idx, pin_count, mode) where pin_count in {1, 4}, mode in {"pre", "post"}
# Values: per-head (alpha, b_K, beta, b_V) tensors
alpha, b_k, beta, b_v = bank[(1, 0, 4, "pre")]
```

---

## Repository Structure

```text
SinkLoop/
├── calibration/
│   ├── Ouro-2.6B-Thinking.pt   # Flagship pre-calibrated alignment checkpoint (7.4 MB)
│   └── SHA256SUMS              # SHA-256 integrity checksum
├── assets/
│   └── architecture.svg        # SinkLoop overview diagram (vector SVG)
├── README.md                   # English documentation
├── README_zh.md                # Chinese documentation
└── LICENSE                     # Apache 2.0 License
```

## License

This project is released under the [Apache 2.0 License](LICENSE).
