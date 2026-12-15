# SinkLoop：面向长上下文循环深度语言模型的对齐式浅层预填充 KV 复用

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

**SinkLoop** 的预校准对齐检查点（`.pt`）与方法总览。

> **发布说明**：当前仓库包含旗舰模型的预校准 SinkLoop 对齐参数文件（`calibration/Ouro-2.6B-Thinking.pt`）与方法总览图。其余模型校准文件、完整实验日志与 Triton 算子源码将在论文正式发表后开源。

<p align="center">
  <img src="assets/architecture.svg" alt="SinkLoop 架构总览" width="100%"/>
</p>

## 项目简介

循环深度（Recurrent-Depth / Looped）语言模型（如 **Ouro**，$R=4$；**Huginn**，$R=16$）在 $R$ 个循环轮次间复用同一套 Transformer 参数块，但这会将预填充（Prefill）计算量与前缀 KV Cache 显存开销同时放大 $R\times$。若直接在深轮中复用浅轮 KV，性能退化不仅源于证据缺失，更关键的是全局 KV 对齐会**破坏首位置注意力汇（Attention Sink）**——将第 0 位置的注意力质量压低 $21\times$（从 `0.555` 骤降至 `0.026`），并使其向第 `1–3` 位置溢出 $400\times$。

**SinkLoop** 采用完全免训练（Training-Free）的四步方案解决上述问题：
1. **浅层预填充（Shallow Prefill）**：长上下文仅执行浅轮（$u \le \bar{u}$；Ouro 为 `u=0`，Huginn 为 `u=3`）。
2. **首位置汇锚定（Initial-Position Sink Pinning）**：仅将最前 4 个位置（$\mathcal{P}=\{0,1,2,3\}$，在 8K 上下文中占比 `<0.05%`）固定保持全深度计算与存储。
3. **零物化 RoPE 前对齐（Zero-Materialization Pre-RoPE Alignment）**：其余所有深轮背景 KV 均不落盘/不物化至显存，而是通过融合的**三块式 Triton 算子**在片上虚拟计算逐头 RoPE 前缩放平移（$\hat{\mathbf{k}}_t^{(v)} = \alpha \mathbf{k}_t^{(\bar{u})} + \mathbf{R}_t \mathbf{b}$，$\hat{\mathbf{v}}_t^{(v)} = \beta \mathbf{v}_t^{(\bar{u})} + \mathbf{d}$）。
4. **按需惰性加深（Demand-Driven Lazy Deepening）**：仅对问题在浅轮中最关注的 Top-10% 证据 token 进行按需深轮补算。

---

## 核心实验结果

### 自由生成质量与前缀开销节省（单卡 A800-40GB，BF16）

| 方法 | 前缀 KV 节省 | Prefill FLOPs 节省 | LongBench 300 F1（Ouro-1.4B / 2.6B / Think / Huginn） | RULER VT Ouro-2.6B（4K / 8K / 16K） |
|---|---:|---:|---|---|
| **Full** | 0% | 0% | 0.169 / 0.315 / 0.416 / 0.148 | 51.5% / 42.0% / 42.0% |
| Shallow copy ($u^*$) | 50.0% | 50.0% | 0.102 / 0.280 / 0.375 / 0.146 | 39.0% / 24.5% / 19.5% |
| FlashLoop-norm (10%) | 45.0% | 44.8% | 0.097 / 0.284 / 0.377 / 0.157 | 36.0% / 33.0% / 34.0% |
| ResidualQuant (INT2) | 60.9% | 0% | — / 0.221 / — / — | — |
| LLA ($r=1$) | 75.0% | 0% | — / 0.232 / — / — | — |
| **SinkLoop（本文）** | **67.5%** | **67.1%** | **0.178 / 0.308 / 0.392 / 0.158** | **48.5% / 47.0% / 36.5%** |

### 单卡并发服务容量与峰值解码吞吐（A800-40GB）

| 负载场景 | 最大并发 Batch（`Full` / `Copy` / **`SinkLoop`**） | 峰值解码吞吐（`Full` / `Copy` / **`SinkLoop`**） | 相对 Copy 收益 |
|---|---:|---:|---:|
| Ouro-2.6B-Thinking · 3.5K | 6 / 12 / **19** | 32.9 / 58.1 / **98.1 tok/s** | **+68.7%**（`3.0×` Full） |
| Ouro-2.6B-Thinking · 8K | 2 / 5 / **8** | 9.7 / 24.5 / **40.4 tok/s** | **+64.7%**（`4.1×` Full） |
| Huginn-3.5B · 3.5K | 5 / 14 / **14** | 58.9 / 120.2 / **94.4 tok/s**（post-RoPE: 118.3） | +10.5% VT @4K |

---

## 预校准对齐文件（`calibration/`）

SinkLoop **无需训练**且不修改任何基座模型权重，仅需一次性在 12 段域外 WikiText-2 文本（每段 384 tokens）上拟合轻量级 `.pt` 参数：

| 校准文件 | 对应基座模型 | 亮点指标 | 文件大小 |
|---|---|---|---:|
| `calibration/Ouro-2.6B-Thinking.pt` | `Ouro-2.6B-Thinking` ($R=4, \bar{u}=0$) | 四模型最低 KL（`0.0454`）、最高 LongBench F1（`0.392`）、最高 `4.1×` Full 吞吐 | 7.4 MB |

### 完整性校验与读取方式

校验 SHA-256：
```bash
cd calibration && shasum -a 256 -c SHA256SUMS
```

使用 PyTorch 安全加载预校准参数（`weights_only=True`）：
```python
import torch

bank, _, _ = torch.load("calibration/Ouro-2.6B-Thinking.pt", weights_only=True)
# 键名: (target_loop, layer_idx, pin_count, mode)，其中 pin_count ∈ {1, 4}，mode ∈ {"pre", "post"}
# 键值: 逐头对齐张量 (alpha, b_K, beta, b_V)
alpha, b_k, beta, b_v = bank[(1, 0, 4, "pre")]
```

---

## 仓库目录结构

```text
SinkLoop/
├── calibration/
│   ├── Ouro-2.6B-Thinking.pt   # 旗舰预校准对齐检查点（7.4 MB）
│   └── SHA256SUMS              # SHA-256 完整性校验表
├── assets/
│   └── architecture.svg        # SinkLoop 方法总览图（矢量 SVG）
├── README.md                   # 英文说明文档
├── README_zh.md                # 中文说明文档
└── LICENSE                     # Apache 2.0 开源协议
```

## 开源协议

本项目基于 [Apache 2.0 协议](LICENSE) 发布。
