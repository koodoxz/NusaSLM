"""Head-to-head benchmark via llama.exe serve: NusaSLM-Nano (33.6M) vs Qwen3.5-9B (Q4_K_M)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\Pato\NusaSLM")
LLAMA_EXE = r"C:\Users\aghaz\AppData\Local\Microsoft\WindowsApps\llama.exe"
NUSASLM_GGUF = ROOT / "artifacts" / "nusaslm-nano-35m-sft-f16.gguf"
QWEN_GGUF = Path(
    r"C:\Users\aghaz\.cache\huggingface\hub\models--filvyb--Qwen3.5-9B-heretic-v2-GGUF"
    r"\snapshots\1ea5060b658fdb7384cda09915d8432bb796165a\Qwen3.5-9B-heretic-v2-Q4_K_M.gguf"
)
VALID_LABELS = ("bearish", "bullish", "neutral")


_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def wait_server(port: int, timeout_s: int = 90) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with _NO_PROXY.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama.exe serve failed to become ready on port {port}")


def post_json(url: str, payload: dict, timeout_s: int = 60) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with _NO_PROXY.open(req, timeout=timeout_s) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_label(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip().lower()
    for tok in re.findall(r"[a-z]+", cleaned):
        if tok in VALID_LABELS:
            return tok
    return ""


def score_model(name: str, gguf_path: Path, samples: list[dict], mode: str, port: int, ctx: int, ngl: int = 99) -> dict:
    real_size_mb = round(os.path.getsize(os.path.realpath(gguf_path)) / 1024 / 1024, 2)
    cmd = [LLAMA_EXE, "serve", "-m", str(gguf_path), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "-ngl", str(ngl)]
    log_f = (ROOT / "artifacts" / f"serve_{port}.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=log_f)
    try:
        wait_server(port, timeout_s=120)
        correct = 0
        valid_fmt = 0
        tp, fp, fn = Counter(), Counter(), Counter()
        t0 = time.time()

        for row in samples:
            prompt_txt = row["text"]
            if mode == "nusaslm":
                res = post_json(
                    f"http://127.0.0.1:{port}/completion",
                    {
                        "prompt": f"<|user|> Classify financial sentiment (bearish, bullish, neutral): {prompt_txt} <|assistant|> ",
                        "n_predict": 6,
                        "temperature": 0.0,
                        "stop": ["<|eos|>"],
                    },
                )
                raw_out = res.get("content", "")
            else:
                res = post_json(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    {
                        "model": "qwen",
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are a financial sentiment classifier. Reply with ONLY one lowercase word: bearish, bullish, or neutral.",
                            },
                            {"role": "user", "content": prompt_txt},
                        ],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                raw_out = res["choices"][0]["message"].get("content", "")

            pred = parse_label(raw_out)
            if pred in VALID_LABELS:
                valid_fmt += 1
            gold = row["label"].lower()
            if pred == gold:
                correct += 1
                tp[gold] += 1
            else:
                if pred in VALID_LABELS:
                    fp[pred] += 1
                fn[gold] += 1

        elapsed = time.time() - t0
        f1s = []
        for lbl in VALID_LABELS:
            prec = tp[lbl] / max(1, tp[lbl] + fp[lbl])
            rec = tp[lbl] / max(1, tp[lbl] + fn[lbl])
            f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)

        return {
            "model": name,
            "gguf_size_mb": real_size_mb,
            "n_samples": len(samples),
            "valid_format_pct": round(100.0 * valid_fmt / len(samples), 2),
            "accuracy_pct": round(100.0 * correct / len(samples), 2),
            "macro_f1_pct": round(100.0 * sum(f1s) / len(f1s), 2),
            "elapsed_s": round(elapsed, 2),
            "ms_per_query": round(1000.0 * elapsed / len(samples), 2),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def main() -> None:
    all_rows = [
        json.loads(ln)
        for ln in (ROOT / "data" / "eval" / "twitter_fin_val.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    samples = all_rows[::20][:50]  # 50 deterministic unseen samples
    r_nusa = score_model("NusaSLM-Nano-35M-SFT (F16, From Scratch)", NUSASLM_GGUF, samples, "nusaslm", 18089, 512, ngl=99)
    print("NUSASLM:", json.dumps(r_nusa), flush=True)
    r_qwen = score_model("Qwen3.5-9B-heretic-v2 (Q4_K_M, Pre-trained 9B)", QWEN_GGUF, samples, "qwen", 18090, 1024, ngl=20)
    print("QWEN9B:", json.dumps(r_qwen), flush=True)

    out = {"samples": len(samples), "results": [r_nusa, r_qwen]}
    (ROOT / "artifacts" / "head_to_head_100.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
