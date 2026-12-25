<p align="center">
  <img src="assets/nusaslm-logo.svg" alt="NusaSLM Logo" width="420">
</p>

<p align="center">
  <a href="https://github.com/koodoxz/NusaSLM/actions/workflows/ci.yml"><img src="https://github.com/koodoxz/NusaSLM/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-16181D?style=flat-square&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/params-33.6M%E2%80%93498.8M%20from%20scratch-B47616?style=flat-square" alt="Parameters">
  <img src="https://img.shields.io/badge/export-native%20GGUF%20v3-157347?style=flat-square" alt="GGUF">
  <img src="https://img.shields.io/badge/tests-28%2F28%20passing-157347?style=flat-square" alt="Tests">
  <img src="https://img.shields.io/badge/license-MIT-646973?style=flat-square" alt="MIT License">
</p>

**A family of specialized Llama-3-class Small Language Models (`33.6M`, `88.1M`, and `498.8M` / `~0.5B` parameters) built 100% from random initialization: custom Byte-Level BPE tokenizer, modern Transformer (`RMSNorm`, interleaved `RoPE`, `SwiGLU`, `GQA`), consumer/Colab GPU pre-training + SFT, Night-School teacher-student router, and a pure-Python `GGUF v3` exporter running natively on `llama.cpp`.**

> **Zero borrowed base weights. Zero `AutoModel` wrappers.** Every weight, tokenizer merge rule, training loop, and GGUF binary header is built and verified from scratch.

---

## 1. Benchmark Highlights (Unseen Financial News Sentiment)

Evaluated on the held-out validation split of [`zeroshot/twitter-financial-news-sentiment`](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) (never seen during tokenizer training, pre-training, or SFT; SHA-256 deduplicated):

### A. Full Held-Out Validation Split (`N = 2,388` unseen headlines)
| Model | Params | Base Weights | File Size (`F16`) | Valid Format | Accuracy | Macro-F1 | Latency / Query | NusaTilik Scan |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Majority-Class Baseline (`neutral`) | n/a | n/a | n/a | n/a | `65.58%` | n/a | n/a | n/a |
| `NusaSLM-Nano-35M-SFT` | `33.6M` | **0 (From Scratch)** | `80.59 MB` | `100.0%` | `83.63%` | `75.46%` | `37.38 ms` | `PASS` |
| `NusaSLM-Small-88M-SFT` | `88.1M` | **0 (From Scratch)** | `192.63 MB` | `99.96%` | `82.71%` | `75.39%` | `21.71 ms` | `PASS` |
| **`NusaSLM-Medium-500M-SFT` (`qa_v2`, Balanced QA + Sentiment)** | **`498.8M`** | **0 (From Scratch)** | **`992.08 MB`** | **`100.0%`** | **`85.55%`** | **`80.65%`** | **`60.84 ms`** | **`PASS`** |
| **`NusaSLM-Medium-500M-SFT` (`v1`, Sentiment Specialist)** | **`498.8M`** | **0 (From Scratch)** | **`992.08 MB`** | **`100.0%`** | **`86.52%`** | **`82.10%`** | **`54.28 ms`** | **`PASS`** |
| **`NusaSLM-Medium-500M-SFT` (`anneal_v1`, Domain Annealed + Balanced QA)** | **`498.8M`** | **0 (From Scratch)** | **`992.08 MB`** | **`100.0%`** | **`87.06%`** | **`82.05%`** | **`56.40 ms`** | **`PASS`** |

#### Quantized Release Builds (`anneal_v1`, [`v1.1.0` GitHub Release](https://github.com/koodoxz/NusaSLM/releases/tag/v1.1.0), `N = 2,388`)
| Quantization | File Size | Ratio vs `F16` | Valid Format | Accuracy | Macro-F1 | Avg Latency | NusaTilik `v1.2.0` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Q8_0`** | `527.43 MB` | `1.88x` | `100.0%` | **`87.02%`** (`-0.04 pp`) | **`81.98%`** (`-0.07 pp`) | `51.21 ms` | `PASS` |
| **`Q4_K_M`** | **`300.48 MB`** | **`3.30x`** | `100.0%` | **`86.77%`** (`-0.29 pp`) | **`81.47%`** (`-0.58 pp`) | **`47.02 ms`** | `PASS` |

### B. Head-to-Head via `llama.exe serve` (`N = 50` stratified unseen samples, same machine: RTX 3060 6GB + 16GB RAM)
| Model | Base Weights | GGUF Size | Valid Format | Accuracy | Macro-F1 | Latency / Query |
|---|---|---|---|---|---|---|
| `Qwen3.5-9B-heretic-v2` (`Q4_K_M`, `enable_thinking=False`, `-ngl 20`) | Pre-trained `9B` | `5,366.37 MB` | `100.0%` | `72.0%` | `72.91%` | `744.47 ms` |
| **`NusaSLM-Nano-35M-SFT` (`F16`)** | **0 (From Scratch)** | **`80.59 MB`** (`66.6x` smaller) | **`100.0%`** | **`82.0%`** (`+10.0%`) | **`73.97%`** | **`33.03 ms`** (`22.5x` faster) |

> **Honest Scope:** `NusaSLM` (`33.6M` to `498.8M`) is a **domain-specialized SLM family**, not a general-purpose encyclopedia (`Medium-500M` was pre-trained from scratch on `826.5M` tokens — `~800M` streamed `FineWeb-Edu` + financial corpora — then domain-annealed on `211.9M` dense financial + replay tokens, totaling `~1.04B` tokens or `~0.10x` Chinchilla scale). On structured financial sentiment classification, **`anneal_v1`** reaches **`87.06%` accuracy / `82.05%` Macro-F1** (`+1.51 pp` accuracy / `+1.40 pp` Macro-F1 over `qa_v2`) and fixes open-ended `QA_INFLATION` explanations, while `ROI` formula accuracy and repetition on multi-sentence definitions remain constrained by `~0.10x` Chinchilla token budget. `NightSchoolRouter` (`src/nusaslm/night_school.py`) keeps open-ended factual QA routed to `7B–9B+` teacher models until a local student passes an automated held-out graduation exam and `NusaTilik` static GGUF inspection.

---

## 2. Pre-Training Curves (100% From Random Initialization)

- **`Nano-35M` (`33,563,136` params — RTX 3060 6GB):** 500 steps (`16,384` tok/step, `bfloat16`, `peak_vram = 2,954.1 MB`) on `8.77M` financial tokens (`val_loss: 9.7113 -> 4.1818`, `ppl: 16,503.07 -> 65.48`; SFT 2 epochs `mean_loss: 0.5903 -> 0.1712`).
- **`Small-88M` (`88,099,584` params — Colab Pro A100):** 4,000 steps (`val_loss: 9.8474 -> 1.6160`, `ppl: 18,910.02 -> 5.03`; SFT 2 epochs `mean_loss: 1.3983 -> 0.8360`).
- **`Medium-500M` (`498,799,360` params — Colab Pro A100):** 12,000 steps (`65,536` tok/step, `~786M` tokens seen over `826.5M`-token `FineWeb-Edu` + financial shard, `27,849.9 tok/s` with `TF32` + fused `AdamW` + `torch.compile`): `val_loss: 9.9188 -> 2.8216` (`ppl: 20,308.0 -> 16.80`); `qa_v2` SFT 2 epochs (`93,927` deduplicated examples): `mean_loss: 1.8706 -> 1.4479`.
- **`Medium-500M` Option B Annealing (`REQ-SLM-014`, `anneal_v1` — Colab A100 40GB):** `--init-weights ckpt_best.pt` (fresh `AdamW`, cosine `lr: 1e-4 -> 1e-5`), 3,000 steps over `211.9M` tokens (`Investopedia` + `financial-economics-reasoning` + `IndustryCorpus2` + `FineWeb-Edu` replay; `24,132.5 tok/s`, `peak_vram = 35,743.3 MB`, `8,147.0s`): `val_loss: 2.7206 -> 1.8323` (`ppl: 15.19 -> 6.25`, `train_loss = 1.8125`, `0.020` train-val gap); followed by `REQ-SLM-013` balanced QA SFT (`2` epochs, `lr = 8e-5`).

![NusaSLM Training Curve](assets/training_curve.svg)

---

## 3. Architecture and Engineering Specs

- **Tokenizer (`REQ-SLM-002`):** From-scratch Rust-backed Byte-Level BPE (`vocab_size = 16,384`) with `Digits(individual_digits=True)` so numbers (`3802`, `$3,737.87`) never merge unpredictably.
- **Model Tiers (`REQ-SLM-003` / `REQ-SLM-012`):**
  - `Nano` (`configs/nano_35m.yaml`): `d_model=512`, `n_layers=8`, `n_heads=8`, `n_kv_heads=4` (GQA 2:1), `d_ff=1,536` (`SwiGLU`), `RMSNorm` (`fp32`), **interleaved `RoPE`** matching `llama.cpp`, tied embeddings (`33,563,136` params).
  - `Small` (`configs/small_88m.yaml`): `d_model=768`, `n_layers=12`, `n_heads=12`, `n_kv_heads=4` (`88,099,584` params; `scripts/colab_train_runner.ipynb`).
  - `Medium` (`configs/medium_500m.yaml`): `d_model=1,280`, `n_layers=27`, `n_heads=20`, `n_kv_heads=4` (GQA 5:1), `d_ff=3,584`, `ctx=1,024`, tied embeddings (`498,799,360` params; `scripts/colab_train_500m.ipynb`).
- **Night-School Router (`REQ-SLM-010`):** SQLite-backed teacher-student router (`src/nusaslm/night_school.py`, `scripts/demo_night_school.py`) with automated `held_out` graduation exam (`>= 90%` accuracy gate) and pre-flight `NusaTilik` GGUF verification.
- **Native GGUF v3 Exporter (`REQ-SLM-007`):** Pure-Python binary writer ([to_gguf.py](src/nusaslm/export/to_gguf.py)) with `INT32` `token_type` metadata and 32-byte tensor alignment, loading directly into stock `llama.cpp` (`llama.exe cli` / `llama.exe serve`).
- **Verified Test Suite:** `28/28` passing tests (`pytest`) covering causality invariance (`< 1e-5` future perturbation diff), 1-batch overfit gate (`< 0.05` loss), NaN circuit breaker, SHA-256 leak-free sharding, multi-turn SFT task normalization, annealing prep (`REQ-SLM-014`), Night-School graduation gates, and GGUF v3 header verification.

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
- [NusaTilik](https://github.com/koodoxz/NusaTilik): Zero-dependency Rust pre-flight static security scanner for local AI models (`GGUF`, `Safetensors`, `ONNX`, `chat_template`, `Pickle`), benchmarked directly on `NusaSLM` artifacts (`v1.2.0`).
