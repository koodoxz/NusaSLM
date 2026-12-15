# Technical Requirements & Architecture Document (TRD)
**Project:** `NusaSLM` — Pure From-Scratch Small Language Model  
**Version:** `1.0.0`  
**Date:** `2026-12-14`  
**Target Hardware:** `NVIDIA GeForce RTX 3060 Laptop (6,144 MiB VRAM, Ampere sm_86, Tensor Cores fp16/bf16)` + `15.26 GB System RAM` | Burst: `Google Colab Tesla T4 (15,360 MiB VRAM, Turing sm_75, fp16)`

---

## 1. System Architecture Pipeline

```text
[Raw Corpus (UTF-8 Text / JSONL)]
        │
        ▼  (1) Deduplication, Hygiene Filter & Document-Level Train/Val Split (98/2)
[Clean Splits: train.jsonl / val.jsonl]
        │
        ├──────────────────────────────┐
        ▼  (2) Train Byte-Level BPE    │
[tokenizer.json + vocab (V = 16,384)]  │
        │                              │
        ▼──────────────────────────────┘
        (3) Tokenize to Contiguous Binary Shards (uint16 memmap)
[train.bin / val.bin]
        │
        ▼  (4) Pre-Training from Random Init (PyTorch AMP + AdamW + Cosine LR)
[Base Checkpoint: ckpt_pretrain.pt + metrics.jsonl]
        │
        ▼  (5) Optional Instruction SFT (Assistant-Only Loss Mask)
[SFT Checkpoint: ckpt_sft.pt]
        │
        ▼  (6) Native GGUF Writer (Llama Tensor Mapping + BPE Metadata)
[nusaslm-f16.gguf] ──► llama-quantize ──► [nusaslm-q8_0.gguf / nusaslm-q4_k_m.gguf]
                                                    │
                                                    ▼  (7) Parity & Throughput Gate
                                          [llama-cli / llama-server]
```

---

## 2. Mathematical Model Specification

Untuk menjamin kompatibilitas **100% *out-of-the-box* dengan `llama.cpp`** (`general.architecture = "llama"`), kita menggunakan arsitektur **Llama-3-Class Decoder-Only Transformer** yang ditulis murni dalam `PyTorch` dari nol:

### 2.1 Komponen Inti
1. **Pre-Normalization (`RMSNorm`):**
   - Dihitung dalam `float32` untuk stabilitas numerik, lalu dikembalikan ke dtype aktif (`fp16`/`bf16`):
     $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \gamma, \quad \epsilon = 10^{-5}$$
   - Tanpa parameter *bias* di seluruh layer linear maupun norm.
2. **Rotary Positional Embeddings (`RoPE`):**
   - Diterapkan pada tensor Query ($Q$) dan Key ($K$) dengan $\theta_{\text{base}} = 10000.0$ (atau $50000.0$ untuk konteks hingga `2048`).
3. **Grouped-Query Attention (`GQA`) + Flash/SDPA:**
   - Menggunakan `torch.nn.functional.scaled_dot_product_attention(..., is_causal=True)` yang otomatis memanggil kernel **FlashAttention / Memory-Efficient Attention** pada `RTX 3060 (sm_86)`.
   - Rasio $n_{\text{heads}} : n_{\text{kv\_heads}} = 2:1$ atau $4:1$ untuk menekan ukuran *KV-cache* saat *inference*.
4. **Feed-Forward Network (`SwiGLU`):**
   $$\text{FFN}(x) = W_{\text{down}}\Big(\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\Big)$$
   dengan dimensi tersembunyi $d_{\text{ff}}$ dibulatkan ke kelipatan `256` terdekat dari $\frac{8}{3} d_{\text{model}}$ agar ramah *Tensor Core alignment*.
5. **Weight Initialization & Tying:**
   - Inisialisasi normal $\mathcal{N}(0, 0.02)$, dengan proyeksi residual (`attn_output`, `ffn_down`) diskalakan $\frac{0.02}{\sqrt{2 \cdot n_{\text{layers}}}}$ sesuai standar GPT/Llama agar varians aktivasi tidak meledak di awal training.
   - **Separate `lm_head` secara default** (atau *untied* saat ekspor `output.weight` di GGUF) agar kompatibel penuh dengan seluruh versi `llama-quantize`.

### 2.2 Konfigurasi Dimensi & Perhitungan Parameter Eksak

Rumus parameter per layer blok Transformer (dengan GQA rasio $g = n_{\text{heads}} / n_{\text{kv}}$ dan kepala berdimensi $d_h = d / n_{\text{heads}}$):
$$P_{\text{layer}} = \underbrace{d^2 + 2 \cdot d \cdot (n_{\text{kv}} d_h) + d^2}_{\text{GQA Projections } (W_q, W_k, W_v, W_o)} + \underbrace{3 \cdot d \cdot d_{\text{ff}}}_{\text{SwiGLU } (W_{\text{gate}}, W_{\text{up}}, W_{\text{down}})} + \underbrace{2d}_{\text{2x RMSNorm}}$$
$$P_{\text{total}} = V \cdot d \ (\text{tok\_emb}) + n_{\text{layers}} \cdot P_{\text{layer}} + d \ (\text{final norm}) + V \cdot d \ (\text{output head, jika untied})$$

| Parameter Konfigurasi | **`NusaSLM-Nano` (~36.5M)** | **`NusaSLM-Small` (~85.3M)** |
|---|---|---|
| `vocab_size` ($V$) | `16,384` | `16,384` |
| `context_length` ($T$) | `512` (train) / `1024` (ext) | `1024` |
| `d_model` ($d$) | `512` | `768` |
| `n_layers` ($L$) | `8` | `12` |
| `n_heads` ($H_q$) | `8` ($d_h = 64$) | `12` ($d_h = 64$) |
| `n_kv_heads` ($H_{kv}$) | `4` (GQA 2:1) | `4` (GQA 3:1) |
| `d_ff` (kelipatan 256) | `1,536` | `2,048` |
| **Embedding + Output Head** (untied) | `16,777,216` (`2 x 8.39M`) | `25,165,824` (`2 x 12.58M`) |
| **Transformer Blocks** ($L \times P_{\text{layer}}$) | `8 x 3,146,752 = 25,174,016` | `12 x 6,292,992 = 75,515,904` |
| **Total Parameter (Tied Emb/Out)** | **`33,563,136` (~33.6M)** | **`88,099,584` (~88.1M)** |
| **Total Parameter (Untied Emb/Out)** | **`41,951,744` (~42.0M)** | **`100,682,496` (~100.7M)** |

*(Dengan **Tied Embeddings** saat training dan duplikasi tensor `output.weight` hanya saat ekspor GGUF bila diperlukan, parameter latih aktif untuk `Small` tepat berada di **`88.1M`** dan `Nano` di **`33.6M`**.)*

---

## 3. Pembuktian Matematis VRAM Budget (`RTX 3060 Laptop 6,144 MiB`)

Jangan pernah menebak apakah model muat di VRAM — hitung secara deterministik untuk **`NusaSLM-Small` (`P = 88.1M`)** pada `RTX 3060 (6,144 MiB)`:

1. **Model Weights + Gradients + AdamW Optimizer States (Mixed Precision AMP):**
   - Master Weights (`fp32`): $4P = 352.4 \text{ MB}$
   - AMP Working Weights (`bf16`/`fp16`): $2P = 176.2 \text{ MB}$
   - Gradients (`fp16`/`fp32`): $\le 4P = 352.4 \text{ MB}$
   - AdamW States ($m, v$ dalam `fp32`): $8P = 704.8 \text{ MB}$
   - **Subtotal Statis Model + Optimizer:** **`~1,585.8 MB` (`~1.55 GiB`)**.
2. **Aktivasi Forward/Backward + Logits (`micro_batch = 4`, `seq_len = 1024`, SDPA FlashAttention):**
   - Dengan FlashAttention/SDPA, matriks atensi $O(T^2)$ **tidak** disimpan di memori global.
   - Aktivasi antar-layer (`12` layer, `B=4, T=1024, d=768, d_ff=2048` dalam `bf16`/`fp16`): `~950 MB`.
   - Tensor Logits akhir (`B=4, T=1024, V=16,384` dalam `fp32` untuk `CrossEntropyLoss`): $4 \times 1024 \times 16384 \times 4 \text{ bytes} \approx 268.4 \text{ MB}$ (+ gradien `268.4 MB`).
   - CUDA Context + PyTorch Allocator Overhead: `~650 MB`.
3. **Total Estimasi Puncak VRAM (`Small-88M`, `micro_batch=4`, `T=1024`):**
   $$1,586 + 950 + 537 + 650 \approx \mathbf{3,723 \text{ MB}} \quad (< 6,144 \text{ MiB batas RTX 3060!})$$

- **Effective Batch Size:** Menggunakan `gradient_accumulation_steps = 16` menghasilkan *effective batch* $4 \times 16 \times 1024 = \mathbf{65,536 \text{ token/step}}$ tanpa pernah melebihi `~4.0 GiB` VRAM!
- Di **Google Colab T4 (`16 GB VRAM`)**: `micro_batch` dapat dinaikkan ke `16` (`grad_accum = 4`) untuk kecepatan throughput maksimal (`fp16`, karena Turing `sm_75` jauh lebih cepat di `fp16` daripada `bf16`; sedangkan `RTX 3060 sm_86` mendukung `bf16` & `fp16` native).

---

## 4. Tokenizer & Data Pipeline Specification

1. **Tokenizer (`REQ-SLM-002`):**
   - Menggunakan library `tokenizers` (Rust-backed HuggingFace `ByteLevelBPETokenizer` yang dilatih **dari nol** di atas `train.jsonl` — bukan `AutoTokenizer.from_pretrained`).
   - *Pre-tokenization:* Byte-level (seperti GPT-2/Llama-3) sehingga **0% `<unk>` token** pada karakter UTF-8 apa pun, termasuk angka, simbol finansial (`$`, `%`, `±`), dan bahasa Indonesia/Inggris.
   - *Digit Splitting Rule:* Wajib mengaktifkan `Split( individual digits )` (`0`–`9` selalu menjadi token terpisah) agar model kecil jauh lebih konsisten membaca angka harga/persentase!
2. **Binary Sharding (`REQ-SLM-001`):**
   - Karena $V = 16,384 < 65,535$, setiap token disimpan sebagai `np.uint16` (`2 bytes/token`).
   - `500 juta token` hanya memakan **`1.0 GB` ruang disk** dan dibaca via `np.memmap` dengan *zero-copy* ke RAM.

---

## 5. Native `GGUF` & `llama.cpp` Compatibility Spec (`REQ-SLM-007`)

Agar file `.gguf` kita langsung dikenali oleh `llama-cli`, `llama-server`, dan `llama-quantize` resmi tanpa *patch* C++:

### 5.1 Metadata Kunci GGUF
- `general.architecture` = `"llama"`
- `general.name` = `"NusaSLM"`
- `llama.context_length` = `1024`
- `llama.embedding_length` = `d_model`
- `llama.block_count` = `n_layers`
- `llama.feed_forward_length` = `d_ff`
- `llama.attention.head_count` = `n_heads`
- `llama.attention.head_count_kv` = `n_kv_heads`
- `llama.attention.layer_norm_rms_epsilon` = `1e-5`
- `llama.rope.dimension_count` = `64`
- `llama.rope.freq_base` = `10000.0`
- `tokenizer.ggml.model` = `"gpt2"` (standar Byte-Level BPE di GGUF) + array `tokens`, `merges`, `token_type`, `bos_token_id`, `eos_token_id`.

### 5.2 Pemetaan Nama Tensor PyTorch → GGUF (`llama.cpp`)
> **Catatan Kritis RoPE Permutation:** `llama.cpp` mengharapkan pasangan dimensi RoPE pada $W_q$ dan $W_k$ dalam urutan *interleaved* `(even, odd)`, sedangkan beberapa implementasi PyTorch memakai *half-split* `(first_half, second_half)`. Untuk menghindari bug klasik di mana output `llama.cpp` menjadi kacau, implementasi RoPE di PyTorch kita **wajib menggunakan tata letak *interleaved* yang identik dengan `llama.cpp`** (atau melakukan permutasi baris pada $W_q, W_k$ saat ekspor) dan diverifikasi dengan **Parity Test** di Hari 2!

| Tensor PyTorch Internal | Nama Tensor Standar GGUF |
|---|---|
| `tok_embeddings.weight` | `token_embd.weight` |
| `layers.{i}.attn_norm.weight` | `blk.{i}.attn_norm.weight` |
| `layers.{i}.attn.wq.weight` | `blk.{i}.attn_q.weight` |
| `layers.{i}.attn.wk.weight` | `blk.{i}.attn_k.weight` |
| `layers.{i}.attn.wv.weight` | `blk.{i}.attn_v.weight` |
| `layers.{i}.attn.wo.weight` | `blk.{i}.attn_output.weight` |
| `layers.{i}.ffn_norm.weight` | `blk.{i}.ffn_norm.weight` |
| `layers.{i}.ffn.w_gate.weight` | `blk.{i}.ffn_gate.weight` |
| `layers.{i}.ffn.w_up.weight` | `blk.{i}.ffn_up.weight` |
| `layers.{i}.ffn.w_down.weight` | `blk.{i}.ffn_down.weight` |
| `norm.weight` | `output_norm.weight` |
| `output.weight` *(atau salinan `tok_embeddings.weight`)* | `output.weight` |

---

## 6. Struktur Direktori Repositori Target (`D:\Pato\NusaSLM`)

*(Akan dibuat bertahap saat masuk fase implementasi — belum dibuat sebelum Gate 0 disetujui)*

```text
D:\Pato\NusaSLM\
├── README.md
├── pyproject.toml
├── docs\
│   ├── 01_BRD.md
│   ├── 02_PRD.md
│   └── 03_TRD.md
├── configs\
│   ├── nano_35m.yaml
│   └── small_88m.yaml
├── src\
│   └── nusaslm\
│       ├── data\          # cleaner.py, sharder.py, dataset.py
│       ├── tokenizer\     # train_bpe.py, wrapper.py
│       ├── model\         # norms.py, rope.py, attention.py, ffn.py, transformer.py
│       ├── train\         # trainer.py, lr_schedule.py, checkpoint.py
│       ├── eval\          # perplexity.py, generation.py
│       └── export\        # to_gguf.py, parity_check.py
├── scripts\
│   └── colab_train_runner.ipynb
└── tests\
    ├── test_tokenizer_roundtrip.py
    ├── test_model_causality_and_shapes.py
    ├── test_trainer_overfit_sanity.py
    └── test_gguf_parity.py
```

---

## 7. Anti-80/20-Trap Verification & TDD Protocol

Saat implementasi dimulai, seluruh kode wajib melewati gerbang pengujian berbasis bukti:
1. **Red → Green TDD per Modul:** Setiap modul (`tokenizer`, `rope/attention`, `trainer`, `to_gguf`) dimulai dari failing test yang menguji perilaku teramati.
2. **Causality Invariance Test:** Ubah token input pada indeks $t > k$, jalankan `forward()`, dan pastikan `torch.max(torch.abs(logits_a[:, :k+1] - logits_b[:, :k+1])) < 1e-5`. Jika gagal, terdapat kebocoran masa depan (*future token leak*).
3. **Single-Batch Overfit Gate:** Sebelum membakar jam GPU di Colab, model `Nano` wajib menurunkan loss pada 1 batch statis dari `~9.70` ($\ln 16384$) ke `< 0.05`.
4. **GGUF Logit/Token Parity Gate:** Jalankan 100 prompt pendek melalui PyTorch (`FP16`) dan `llama-cli --temp 0 -n 1` pada file `nusaslm-f16.gguf`; kesesuaian *greedy next-token* wajib `>= 99%` sebelum model dikuantisasi ke `Q8_0` / `Q4_K_M`.
