# Product Requirements Document (PRD)
**Project:** `NusaSLM` — Pure From-Scratch Small Language Model  
**Version:** `1.0.0`  
**Date:** `2026-12-14`  
**References:** `01_BRD.md`, `03_TRD.md`

---

## 1. Product Vision & Target Users

`NusaSLM` adalah paket rekayasa *Small Language Model* yang transparan, dapat direproduksi dari nol, dan siap dijalankan secara lokal di `llama.cpp`.

### Target Persona
1. **Senior ML / Systems Reviewer (GitHub & LinkedIn):** Mengaudit kode untuk memastikan tidak ada bobot curian/*pre-trained* tersembunyi, mengecek kerapian arsitektur, pengujian, kurva `val_loss`, dan mencoba langsung file `.gguf`.
2. **Local Edge User (`llama.cpp` CLI / Server):** Menjalankan model `.gguf` (`Q8_0` / `Q4_K_M`) pada laptop `6 GB VRAM` atau CPU murni dengan kecepatan tinggi (`> 80 tok/s` di RTX 3060) dan konsumsi memori `< 250 MB`.
3. **Project Owner / Researcher:** Menggunakan *pipeline* yang sama untuk melatih varian model domain spesifik berikutnya tanpa menulis ulang infrastruktur dasar.

---

## 2. Functional Requirements

Setiap perubahan kode produksi nantinya **wajib** memetakan diri ke salah satu `REQ-SLM-XXX` di bawah ini:

| Req ID | Nama Modul | Deskripsi Kebutuhan Fungsional | Kriteria Penerimaan (Acceptance Criteria) |
|---|---|---|---|
| **REQ-SLM-001** | **Corpus Cleaner & Sharder** | Membersihkan teks mentah, membuang duplikat/artefak rusak, membagi `train` (`98%`) & `val` (`2%`) tanpa kebocoran dokumen, dan menulis token ke file biner `uint16` (`memmap`). | 0 dokumen tumpang tindih antara `train` dan `val` (diverifikasi via SHA-256 hash dokumen); konsumsi RAM saat *streaming* `< 500 MB`. |
| **REQ-SLM-002** | **From-Scratch Tokenizer** | Melatih *Byte-Level BPE Tokenizer* murni dari korpus `train` (tanpa mengunduh tokenizer `tiktoken`/`Llama`/`Qwen`). | `vocab_size = 16,384` (atau `32,768`), mendukung token spesial (`<|bos|>`, `<|eos|>`, `<|pad|>`, `<|user|>`, `<|assistant|>`), *round-trip* `decode(encode(x)) == x` 100% lulus pada teks ASCII & UTF-8 Indonesia/Inggris. |
| **REQ-SLM-003** | **Modern Decoder Architecture** | Implementasi `PyTorch` murni arsitektur *Llama-style Decoder* dari bobot nol (`RMSNorm`, `RoPE`, `SwiGLU`, `GQA`, *tied embeddings* opsional). | Lulus uji *causal masking* (mengubah token masa depan `t+k` menghasilkan perubahan gradien `0.0` pada posisi `<= t`), jumlah parameter sesuai spesifikasi (`±1%`), bebas ketergantungan `transformers.AutoModel`. |
| **REQ-SLM-004** | **Deterministic Pre-Training Engine** | Loop *pre-training* mendukung `AMP (fp16/bf16)`, *gradient accumulation*, *cosine LR + warmup*, *grad clipping*, serta *atomic checkpoint & resume*. | Mampu *overfit* 1 batch kecil hingga `loss < 0.05` dalam `< 200` step (bukti gradien sehat); puncak VRAM di `RTX 3060` `<= 5,200 MiB`; `--resume` melanjutkan step tanpa lonjakan loss. |
| **REQ-SLM-005** | **Optional SFT (Instruction Tuning)** | Tahap *Supervised Fine-Tuning* ringan di atas *base checkpoint* hasil `REQ-SLM-004` dengan *loss masking* hanya pada token jawaban (`<|assistant|>`). | Token *prompt* (`<|user|>`) memiliki label `-100` (tidak dihitung ke dalam loss); format tanya-jawab/instruksi berhenti tepat di `<|eos|>`. |
| **REQ-SLM-006** | **Quantitative Evaluation Suite** | Mengukur kualitas model pada `val` split yang tidak pernah terlihat selama training. | Menghasilkan laporan JSON/Markdown berisi `val_loss`, `perplexity (PPL)`, kurva penurunan loss terhadap jumlah token, serta perbandingan terhadap *random-init baseline* dan *unigram/bigram baseline*. |
| **REQ-SLM-007** | **Native GGUF Exporter** | Mengonversi *checkpoint* `PyTorch` + *tokenizer* langsung menjadi file `.gguf` (`FP16`, lalu dikuantisasi ke `Q8_0` & `Q4_K_M`). | File `.gguf` berhasil dimuat oleh `llama-cli` / `llama-server` standar tanpa modifikasi C++; selisih *top-1 next-token prediction* antara PyTorch `FP16` dan `llama.cpp FP16` konsisten (`>= 99%` kesamaan pada 100 prompt uji). |
| **REQ-SLM-008** | **Reproducibility & Portfolio Kit** | Dokumentasi teknis, kartu model (*Model Card*), skrip *benchmark* kecepatan (`tok/s`), dan notebook Colab siap jalan. | Orang lain dapat menjalankan *inference* `.gguf` dalam `< 2 menit` dan memverifikasi ulang hasil evaluasi dari perintah satu baris. |

---

## 3. Product Tiers (Ukuran Model yang Didukung)

Untuk memastikan fleksibilitas antara pelatihan lokal (`RTX 3060 6GB`) dan pelatihan `Colab T4 (16GB)`, produk mendefinisikan dua profil konfigurasi resmi:

1. **`NusaSLM-Nano` (`~35M` Parameter)**
   - **Peran:** *Fast iteration*, verifikasi *end-to-end* di laptop lokal `RTX 3060 6GB`, dan *baseline* wajib yang **pasti selesai** sebelum Hari 4.
   - **Ukuran File `.gguf`:** `~70 MB` (`FP16`) / `~22 MB` (`Q4_K_M`).
2. **`NusaSLM-Small` (`~85M` Parameter)**
   - **Peran:** Rilis utama portofolio (dilatih di `Colab T4 16GB` atau *overnight* di `RTX 3060 6GB` dengan *gradient accumulation*).
   - **Ukuran File `.gguf`:** `~170 MB` (`FP16`) / `~52 MB` (`Q4_K_M`).

*(Detail dimensi layer `d_model`, `n_layers`, `n_heads`, `n_kv_heads` diatur pada `03_TRD.md`.)*

---

## 4. Jadwal Eksekusi 7 Hari & Milestone Gates

Tidak ada tahap yang boleh melompati *Gate* verifikasi tahap sebelumnya:

| Hari | Fase | Deliverable Utama | Exit Gate (Syarat Lulus) |
|---|---|---|---|
| **Hari 1** | **Gate 0 & Core Skeleton** | Kunci Track (A/B), struktur repo, `REQ-SLM-002` (Tokenizer) & `REQ-SLM-003` (Model PyTorch). | Unit test *round-trip* tokenizer & *causal mask* model lulus 100%. |
| **Hari 2** | **Early GGUF & Sanity Gate** | `REQ-SLM-004` (Trainer) + `REQ-SLM-007` (GGUF Exporter diuji pada bobot awal). | Model berhasil *overfit* 1 batch (`loss < 0.05`) **DAN** file `.gguf` uji coba berhasil dibuka di `llama.cpp` lokal! *(Menghilangkan risiko R-04 sejak dini.)* |
| **Hari 3** | **Dataset Curation & Sharding** | `REQ-SLM-001` selesai: korpus dibersihkan, dide-duplikasi, dan diubah ke `train.bin` / `val.bin`. | 0% *leakage* terverifikasi; statistik token & distribusi dokumen tercatat di laporan data. |
| **Hari 4** | **Pre-Training Run (`Nano-35M` / `Small-85M`)** | Eksekusi *pre-training* dari bobot nol (lokal RTX 3060 + Colab T4), pantau telemetri loss. | `val_loss` turun monoton secara sehat jauh di bawah *baseline* acak (`ln(V) ≈ 9.70`), bebas `NaN`. |
| **Hari 5** | **Optional SFT & Quantization** | `REQ-SLM-005` (SFT ringan) + ekspor final `.gguf` (`FP16`, `Q8_0`, `Q4_K_M`) + uji `llama.cpp`. | Parity test PyTorch vs `llama.cpp` lulus; benchmark `tok/s` & VRAM diukur langsung dari tool. |
| **Hari 6** | **Evaluation & Adversarial Audit** | `REQ-SLM-006` selesai: laporan *Perplexity*, contoh generasi jujur (termasuk batas kemampuan model). | Seluruh klaim angka memiliki log eksekusi nyata (*Zero Hallucinated Metrics*). |
| **Hari 7** | **Portfolio Packaging & Publish** | `REQ-SLM-008`: `README.md` final, grafik kurva training, rilis HuggingFace/GitHub, dan materi LinkedIn. | Repo bersih (`0` warning/dead code), siap dipublikasikan. |
