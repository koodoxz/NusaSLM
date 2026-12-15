# Business Requirements Document (BRD)
**Project:** `NusaSLM` — Pure From-Scratch Small Language Model  
**Version:** `1.0.0`  
**Date:** `2026-12-14`  
**Status:** Draft for Owner Approval (Gate 0)

---

## 1. Executive Summary & Problem Statement

Mayoritas proyek "pembuatan LLM" di tingkat independen maupun portofolio rekayasa sebenarnya hanyalah:
1. *Wrapper* API di atas model komersial, atau
2. *Fine-tuning* (`LoRA` / `QLoRA`) di atas *base weights* pihak ketiga (Llama, Qwen, Mistral), atau
3. Penggunaan *auto-runner* lokal yang memaksa kuantisasi ekstrem (`2-bit`) pada hardware konsumen sehingga merusak kualitas penalaran model.

**Masalah yang diselesaikan proyek ini:**  
Membangun **satu ekosistem Small Language Model (SLM) murni dari nol (*zero pre-trained weights*, *zero borrowed tokenizer*)** yang dapat dilatih pada GPU kelas konsumen (`RTX 3060 Laptop 6 GB VRAM` + `Google Colab T4 16 GB`), dievaluasi secara objektif (*out-of-sample*), dan diekspor secara *native* ke format **`GGUF`** agar dapat dijalankan langsung di **`llama.cpp`** oleh siapa saja.

---

## 2. Business & Strategic Objectives

| ID | Objektif | Indikator Keberhasilan Terukur |
|---|---|---|
| **BO-01** | **Kredibilitas Portofolio Engineering (GitHub & LinkedIn)** | Repositori publik berisi kode *end-to-end* (tokenizer, model, training loop, evaluasi, konverter GGUF), kurva `train/val loss` asli, serta file `.gguf` yang dapat diuji publik tanpa ketergantungan pada *base model* orang lain. |
| **BO-02** | **Kemandirian Infrastruktur Lokal ($0 Cloud Lock-in)** | Seluruh proses pengembangan, uji unit, *overfit sanity*, kuantisasi, dan *inference* berjalan di laptop lokal (`RTX 3060 6GB` / `16GB RAM`), dengan `Colab` hanya dipakai sebagai akselerator *epoch* panjang. |
| **BO-03** | **Waktu Eksekusi Terbatas (1 Minggu)** | Selesai dari spesifikasi hingga rilis `.gguf` + dokumentasi dalam maksimal **7 hari kalender**. |
| **BO-04** | **Pondasi Riset Internal ke Depan** | Arsitektur yang dibangun dapat dipakai ulang untuk model spesialis kuantitatif/makroekonomi internal di tahap berikutnya. |

---

## 3. Aturan Positioning Publik (Anti-Hype & Peer-Review Safe)

Untuk menjaga reputasi teknis tingkat tinggi di LinkedIn dan GitHub, komunikasi publik **wajib** mematuhi batas berikut:

### Klaim yang DILARANG (Rentan Dipatahkan Engineer Lain)
- Mengklaim *"LLM pertama buatan Indonesia"* (karena riset akademis/komunitas Indonesia seperti IndoBERT, IndoGPT, dan eksperimen *pre-training* kampus sudah pernah ada).
- Mengklaim model `35M–85M` parameter memiliki kemampuan penalaran umum setara model `7B–70B` yang dilatih triliunan token.

### Klaim yang DIWAJIBKAN (Faktual, Kuat, & Tahan Audit)
- **"100% Trained From Scratch (Zero Base Weights)"**: Bobot diinisialisasi acak (*random initialization*), *tokenizer* dilatih sendiri dari korpus mentah, bukan *fine-tune* Qwen/Llama.
- **"Modern Llama-3-Class Micro-Architecture"**: Menggunakan `RMSNorm`, `Rotary Positional Embeddings (RoPE)`, `SwiGLU`, dan `Grouped-Query Attention (GQA)` — bukan kode tutorial `GPT-2` tahun 2019.
- **"Consumer-GPU Trained & Native `llama.cpp` GGUF Compatible"**: Dilatih pada keterbatasan `6 GB – 16 GB VRAM` dengan bukti *telemetry* memori/loss lengkap, lalu diekspor ke `.gguf` (`FP16`, `Q8_0`, `Q4_K_M`) yang langsung berjalan di `llama.cpp` standar.

---

## 4. Matriks Keputusan Domain: Track A vs Track B

Karena anggaran komputasi 1 minggu terbatas pada ~`300M – 1.5B` token pelatihan, pemilihan ruang lingkup bahasa/domain sangat menentukan apakah output model terlihat **tajam** atau **dangkal**.

| Kriteria | **Track A: General Bilingual Mini-LLM (`~50M–85M` params)** | **Track B: Macro & Financial Domain SLM (`~25M–50M` params)** |
|---|---|---|
| **Fokus Tugas** | Melengkapi teks, penjelasan konsep dasar, dan tanya-jawab ringkas (Indonesia + Inggris bersih). | Membaca berita/rilis makro (CPI, PPI, FOMC), merangkum skenario rezim volatilitas, dan teks analitis finansial terstruktur. |
| **Kebutuhan Data** | Besar (`500M – 1.5B` token bersih: mis. subset *FineWeb-Edu* + Wikipedia/korpus Indonesia bersih). | Lebih padat & terfokus (`100M – 400M` token teks finansial/makro + sintesis laporan terstruktur bebas bocoran). |
| **Waktu Training (Colab T4 / RTX 3060)** | `~8 – 18 jam` total *wall-clock* untuk hasil koheren. | `~2 – 6 jam` total *wall-clock* karena kosakata & distribusi domain jauh lebih sempit. |
| **Daya Tarik LinkedIn** | Mudah dipahami audiens umum (*"chat/generate teks bahasa Indonesia/Inggris dari nol"*). | **Sangat unik & menonjol** bagi *recruiter fintech/quant/AI engineer* karena koherensi domain jauh lebih tinggi pada ukuran parameter kecil. |
| **Risiko Utama** | Pada `<100M` parameter, pengetahuan ensiklopedis umum pasti terbatas (rawan halusinasi fakta umum). | Membutuhkan kurasi dataset finansial/makro yang rapi di Hari 2 sebelum *training*. |

> **Rekomendasi Engineering Advisor:**  
> Arsitektur kode pada `03_TRD.md` dirancang **100% identik** untuk kedua track (hanya berbeda korpus input pada tahap pelatihan *tokenizer* dan *pre-training*). Namun untuk rilis perdana 1 minggu yang paling tajam secara kualitas output, **Track B** (atau **Hybrid: Bilingual Financial/Analytical Micro-LLM**) memiliki rasio *kualitas-per-jam-GPU* paling tinggi. Keputusan akhir dikunci oleh Anda pada **Gate 0**.

---

## 5. Non-Goals (Di Luar Ruang Lingkup Minggu Ini)

1. **Bukan pengganti LLM frontier (`70B+`)** untuk *coding assistant* umum atau percakapan multi-topik bebas halusinasi.
2. **Tidak membangun engine C++/CUDA pengganti `llama.cpp`** — kita memanfaatkan `llama.cpp` sebagai *target runtime* industri dan memfokuskan upaya pada pembuatan model + konverter `GGUF` murni.
3. **Tidak terhubung langsung ke eksekusi order live MT4/MT5** — proyek ini sepenuhnya terisolasi dari armada trading produksi.

---

## 6. Risk & Failure Mode Register

| ID | Risiko / Failure Mode | Dampak | Mitigasi Teknis |
|---|---|---|---|
| **R-01** | **Out-of-Memory (OOM) pada `RTX 3060 6GB`** | Training gagal di tengah jalan | Batasi *micro-batch size* (`2–8`), gunakan *gradient accumulation*, `AMP fp16/bf16`, konteks `512–1024`, dan verifikasi rumus VRAM di `03_TRD.md` sebelum run penuh. |
| **R-02** | **Colab Disconnect sebelum selesai** | Kehilangan progres jam training | Wajib simpan *checkpoint* otomatis ke Google Drive setiap `N` step (`model`, `optimizer`, `scheduler`, `step`, `rng_state`) dengan fitur `--resume`. |
| **R-03** | **Model *divergent* (`NaN` loss)** | Waktu GPU terbuang sia-sia | Gunakan `RMSNorm` *fp32 upcast*, *linear warmup*, `grad_clip = 1.0`, dan *circuit breaker* otomatis yang menghentikan proses jika `loss` bernilai `NaN/Inf`. |
| **R-04** | **Ketidakcocokan format `GGUF` di `llama.cpp`** | Model jalan di PyTorch tapi gagal dimuat `llama.cpp` | Uji konversi `GGUF` pada model *dummy/random weights* di **Hari 2** (sebelum *full training*), bukan menunggu Hari 5. |
| **R-05** | **Garbage-In Garbage-Out pada Dataset** | Model fasih tapi mengulang teks sampah / HTML kotor | Terapkan tahap deduplikasi, filter panjang karakter, rasio huruf-ke-simbol, dan pemisahan ketat `train` vs `val` (0% *data leakage*). |
