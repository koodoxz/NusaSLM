"""Interactive Domain Chat & Night-School CLI for NusaSLM."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from nusaslm.eval.metrics import generate_greedy
from nusaslm.model import ModelConfig, NusaTransformer
from nusaslm.tokenizer import NusaTokenizer
from nusaslm.train import load_checkpoint

DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive NusaSLM domain chat")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--config", default="configs/nano_35m.yaml")
    p.add_argument("--ckpt", default="artifacts/ckpt_sft.pt")
    p.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    p.add_argument("--max-new-tokens", type=int, default=64)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = ModelConfig(**yaml.safe_load((root / args.config).read_text(encoding="utf-8")))
    tok = NusaTokenizer.load(root / args.tokenizer)
    model = NusaTransformer(cfg).to(device)
    load_checkpoint(root / args.ckpt, model, map_location=device)
    model.eval()

    print(f"NusaSLM Chat Ready ({cfg.model_name}, device={device}). Type 'exit' to quit.")
    while True:
        user_msg = input("\nYou> ").strip()
        if not user_msg or user_msg.lower() in ("exit", "quit"):
            break
        prompt = f"<|user|> {user_msg} <|assistant|> "
        ids = tok.encode(prompt, add_bos=True, add_eos=False)
        out_ids = generate_greedy(
            model,
            ids,
            max_new_tokens=args.max_new_tokens,
            eos_id=tok.eos_id,
            device=device,
        )
        reply = tok.decode(out_ids[len(ids) :]).strip()
        print(f"NusaSLM> {reply}")


if __name__ == "__main__":
    main()
