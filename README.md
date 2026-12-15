<p align="center">
  <img src="assets/nusaslm-logo.svg" alt="NusaSLM Logo" width="420">
</p>

<p align="center">
  <a href="https://github.com/koodoxz/NusaSLM/actions/workflows/ci.yml"><img src="https://github.com/koodoxz/NusaSLM/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-16181D?style=flat-square&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/params-33.6M%20from%20scratch-B47616?style=flat-square" alt="Parameters">
  <img src="https://img.shields.io/badge/export-native%20GGUF%20v3-157347?style=flat-square" alt="GGUF">
  <img src="https://img.shields.io/badge/tests-16%2F16%20passing-157347?style=flat-square" alt="Tests">
  <img src="https://img.shields.io/badge/license-MIT-646973?style=flat-square" alt="MIT License">
</p>

**A specialized Llama-3-class Small Language Model (`33,563,136` parameters) built 100% from random initialization: custom Byte-Level BPE tokenizer, modern Transformer (`RMSNorm`, interleaved `RoPE`, `SwiGLU`, `GQA`), consumer-GPU pre-training + SFT, and a pure-Python `GGUF v3` exporter running natively on `llama.cpp`.**

> **Zero borrowed base weights. Zero `AutoModel` wrappers.** Every weight, tokenizer merge rule, training loop, and GGUF binary header is built and verified from scratch.

---

## 1. Benchmark Highlights (Unseen Financial News Sentiment)

Evaluated on the held-out validation split of [`zeroshot/twitter-financial-news-sentiment`](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) (never seen during tokenizer training, pre-training, or SFT; SHA-256 deduplicated):

### A. Full Held-Out Validation Split (`N = 2,388` unseen headlines)
| Model | Base Weights | File Size | Valid Format | Accuracy | Macro-F1 | Latency / Query |
|---|---|---|---|---|---|---|
| Majority-Class Baseline (`neutral`) | n/a | n/a | n/a | `65.58%` | n/a | n/a |
| **`NusaSLM-Nano-35M-SFT` (`F16`)** | **0 (From Scratch)** | **`80.59 MB`** | **`100.0%`** | **`83.63%`** | **`75.46%`** | **`37.38 ms`** |

### B. Head-to-Head via `llama.exe serve` (`N = 50` stratified unseen samples, same machine: RTX 3060 6GB + 16GB RAM)
| Model | Base Weights | GGUF Size | Valid Format | Accuracy | Macro-F1 | Latency / Query |
|---|---|---|---|---|---|---|
| `Qwen3.5-9B-heretic-v2` (`Q4_K_M`, `enable_thinking=False`, `-ngl 20`) | Pre-trained `9B` | `5,366.37 MB` | `100.0%` | `72.0%` | `72.91%` | `744.47 ms` |
| **`NusaSLM-Nano-35M-SFT` (`F16`)** | **0 (From Scratch)** | **`80.59 MB`** (`66.6x` smaller) | **`100.0%`** | **`82.0%`** (`+10.0%`) | **`73.97%`** | **`33.03 ms`** (`22.5x` faster) |

> **Honest Scope:** `NusaSLM-Nano` is a **domain-specialized `33.6M` SLM**, not a general-purpose assistant. General knowledge and open-ended reasoning remain the domain of `7B+` models; on narrow, structured financial classification, a `33.6M` model trained from scratch outperforms a zero-shot `9B` model at `1/66` the disk footprint and `22.5x` lower latency.

---

## 2. Training Curve (From Random Init on RTX 3060 6GB)

Pre-trained for 500 steps (`16,384` tokens/step, `bfloat16`, `peak_vram = 2,954.1 MB`) on `8,773,524` deduplicated financial tokens:
- **Step 0:** `val_loss = 9.7113` (`Perplexity = 16,503.07`)
- **Step 499:** `val_loss = 4.1818` (`Perplexity = 65.48`)
- **SFT (2 Epochs, assistant-only `-100` loss masking):** `mean_loss: 0.5903 -> 0.1712`

![NusaSLM Training Curve](assets/training_curve.svg)

---

## 3. Architecture and Engineering Specs

- **Tokenizer (`REQ-SLM-002`):** From-scratch Rust-backed Byte-Level BPE (`vocab_size = 16,384`) with `Digits(individual_digits=True)` so numbers (`3802`, `$3,737.87`) never merge unpredictably.
- **Model (`REQ-SLM-003`):**
  - `Nano`: `d_model=512`, `n_layers=8`, `n_heads=8`, `n_kv_heads=4` (GQA 2:1), `d_ff=1,536` (`SwiGLU`), `RMSNorm` (`fp32`), **interleaved `RoPE`** matching `llama.cpp`, tied embeddings (`33,563,136` params).
  - `Small` (`configs/small_88m.yaml`): `88,099,584` params ready for Colab T4 (`scripts/colab_train_runner.ipynb`).
- **Native GGUF v3 Exporter (`REQ-SLM-007`):** Pure-Python binary writer ([to_gguf.py](src/nusaslm/export/to_gguf.py)) with `INT32` `token_type` metadata and 32-byte tensor alignment, loading directly into stock `llama.cpp` (`llama.exe cli` / `llama.exe serve`).
- **Verified Test Suite:** `16/16` passing tests (`pytest`) covering causality invariance (`< 1e-5` future perturbation diff), 1-batch overfit gate (`< 0.05` loss), NaN circuit breaker, SHA-256 leak-free sharding, and GGUF v3 header verification.

---

## 4. Quickstart and Reproduction

```bash
# 1. Run unit & integration tests
PYTHONPATH=src python -m pytest -v

# 2. Run inference directly in llama.cpp
llama cli -st -m artifacts/nusaslm-nano-35m-sft-f16.gguf \
  -p "<|user|> Classify financial sentiment (bearish, bullish, neutral): Gold surges as US CPI cools below forecast. <|assistant|> " \
  -n 6 --temp 0
```

---

## 5. Specification and Documentation
- [01_BRD.md](docs/01_BRD.md): Business objectives, public positioning rules, and risk register
- [02_PRD.md](docs/02_PRD.md): Functional requirements (`REQ-SLM-001` to `REQ-SLM-008`) and 7-day gates
- [03_TRD.md](docs/03_TRD.md): Mathematical spec, RTX 3060 VRAM proof, and GGUF tensor map

## Companion Project
- [NusaTilik](https://github.com/koodoxz/NusaTilik): Zero-dependency Rust pre-flight static security scanner for local AI models (`GGUF`, `Safetensors`, `chat_template`, `Pickle`), benchmarked directly on `NusaSLM` artifacts.
