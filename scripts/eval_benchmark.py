"""REQ-SLM-006: Held-out benchmark on unseen financial news & PhraseBank sentences."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import torch
import yaml

from nusaslm.eval import generate_greedy
from nusaslm.model import ModelConfig, NusaTransformer
from nusaslm.tokenizer import NusaTokenizer
from nusaslm.train import load_checkpoint

ROOT = Path(r"D:\Pato\NusaSLM")


def eval_split(model, tok, jsonl_path: Path, prompt_prefix: str, valid_labels: tuple[str, ...], device: str) -> dict:
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    correct = 0
    valid_fmt = 0
    tp = Counter()
    fp = Counter()
    fn = Counter()
    label_counts = Counter(r["label"] for r in rows)

    t0 = time.time()
    for r in rows:
        prompt = f"<|user|> {prompt_prefix}: {r['text']} <|assistant|> "
        p_ids = tok.encode(prompt, add_bos=True, add_eos=False)
        out_ids = generate_greedy(model, p_ids, max_new_tokens=6, eos_id=tok.eos_id, device=device)
        gen_text = tok.decode(out_ids[len(p_ids):], skip_special_tokens=True).strip().lower()
        pred = gen_text.split()[0].strip(".,:;!") if gen_text else ""
        if pred in valid_labels:
            valid_fmt += 1
        gold = r["label"].lower()
        if pred == gold:
            correct += 1
            tp[gold] += 1
        else:
            if pred in valid_labels:
                fp[pred] += 1
            fn[gold] += 1

    elapsed = time.time() - t0
    f1s = []
    for lbl in valid_labels:
        prec = tp[lbl] / max(1, tp[lbl] + fp[lbl])
        rec = tp[lbl] / max(1, tp[lbl] + fn[lbl])
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)

    maj_acc = max(label_counts.values()) / len(rows)
    return {
        "dataset": jsonl_path.name,
        "n_samples": len(rows),
        "valid_format_pct": round(100.0 * valid_fmt / len(rows), 2),
        "accuracy_pct": round(100.0 * correct / len(rows), 2),
        "macro_f1_pct": round(100.0 * sum(f1s) / len(f1s), 2),
        "majority_baseline_pct": round(100.0 * maj_acc, 2),
        "elapsed_s": round(elapsed, 2),
        "ms_per_query": round(1000.0 * elapsed / len(rows), 2),
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ModelConfig(**yaml.safe_load((ROOT / "configs" / "nano_35m.yaml").read_text(encoding="utf-8")))
    tok = NusaTokenizer.load(ROOT / "artifacts" / "tokenizer.json")
    model = NusaTransformer(cfg).to(device)
    load_checkpoint(ROOT / "artifacts" / "ckpt_sft.pt", model, map_location=device)
    model.eval()

    results = []
    tw_path = ROOT / "data" / "eval" / "twitter_fin_val.jsonl"
    if tw_path.exists():
        results.append(eval_split(
            model, tok, tw_path,
            "Classify financial sentiment (bearish, bullish, neutral)",
            ("bearish", "bullish", "neutral"),
            device,
        ))
    pb_path = ROOT / "data" / "eval" / "phrasebank_val.jsonl"
    if pb_path.exists():
        results.append(eval_split(
            model, tok, pb_path,
            "Classify financial sentence (positive, negative, neutral)",
            ("positive", "negative", "neutral"),
            device,
        ))
    report = {"model": "nusaslm-nano-35m-sft", "device": device, "results": results}
    out_path = ROOT / "artifacts" / "benchmark_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
