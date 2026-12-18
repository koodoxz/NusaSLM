"""Live Night-School Router demo wiring NusaSLM-Small 88M, NusaTilik Gate, and an optional OpenAI-compatible teacher."""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict

from nusaslm.night_school import (
    JOBS,
    NightSchoolRouter,
    NightSchoolStore,
    format_job_prompt,
    verify_gguf_with_nusatilik,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post_json(url: str, payload: Dict[str, Any], timeout_s: int = 30) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with _NO_PROXY.open(req, timeout=timeout_s) as r:
        return json.loads(r.read().decode("utf-8"))


def _make_student_fn(student_url: str):
    def student_fn(job: str, text: str) -> Dict[str, Any]:
        prompt = f"<|user|> {format_job_prompt(job, text)} <|assistant|> "
        res = _post_json(
            f"{student_url.rstrip('/')}/completion",
            {"prompt": prompt, "n_predict": 48, "temperature": 0.0, "stop": ["<|eos|>", "<|user|>"]},
        )
        raw = res.get("content", "").strip()
        if job == "sentiment":
            m = re.search(r"\b(bearish|bullish|neutral)\b", raw.lower())
            return {"sentiment": m.group(1) if m else raw}
        if job == "priority":
            m = re.search(r"\b(high|medium|low)\b", raw.lower())
            return {"priority": m.group(1) if m else raw}
        if job == "brief":
            return {"brief": raw}
        return {"raw": raw}

    return student_fn


def _make_teacher_fn(teacher_url: str, teacher_model: str):
    def teacher_fn(job: str, text: str) -> Dict[str, Any]:
        prompt = format_job_prompt(job, text)
        res = _post_json(
            f"{teacher_url.rstrip('/')}/chat/completions",
            {
                "model": teacher_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 120,
            },
            timeout_s=60,
        )
        raw = res["choices"][0]["message"]["content"].strip()
        if job == "sentiment":
            m = re.search(r"\b(bearish|bullish|neutral)\b", raw.lower())
            return {"sentiment": m.group(1) if m else raw}
        if job == "priority":
            m = re.search(r"\b(high|medium|low)\b", raw.lower())
            return {"priority": m.group(1) if m else raw}
        if job == "brief":
            return {"brief": raw}
        return {"raw": raw}

    return teacher_fn


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NusaSLM Night-School Router interactive demo")
    p.add_argument("--gguf", default=str(DEFAULT_ROOT / "artifacts" / "small_88m" / "nusaslm-small-88m-sft-f16.gguf"))
    p.add_argument("--db", default=str(DEFAULT_ROOT / "data" / "night_school_demo.db"))
    p.add_argument("--nusatilik-bin", default=None)
    p.add_argument("--student-url", default="http://127.0.0.1:18092")
    p.add_argument("--teacher-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--teacher-model", default="local-teacher")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    gguf_path = Path(args.gguf)
    if gguf_path.exists():
        gate = verify_gguf_with_nusatilik(gguf_path, nusatilik_bin=args.nusatilik_bin)
        print(f"[NusaTilik Gate] checked={gate['checked']} passed={gate['passed']}")
        if not gate["passed"]:
            raise SystemExit("Refusing to load GGUF: NusaTilik security gate FAILED")

    store = NightSchoolStore(args.db, held_out_every=3)
    router = NightSchoolRouter(
        store=store,
        teacher_fn=_make_teacher_fn(args.teacher_url, args.teacher_model),
        student_fn=_make_student_fn(args.student_url),
    )
    print("Night-School Router ready. Commands: <sentiment|priority|extract|brief> <text> | status | quit")
    while True:
        line = input("\nNS> ").strip()
        if not line or line.lower() in ("quit", "exit"):
            break
        if line.lower() == "status":
            for job in JOBS:
                print(f"  {job:10s} -> owner={store.get_owner(job)}")
            continue
        parts = line.split(" ", 1)
        if len(parts) != 2 or parts[0] not in JOBS:
            print("Usage: <sentiment|priority|extract|brief> <text> | status | quit")
            continue
        job, text = parts
        out = router.handle(job, text)
        print(f"[{out['owner'].upper()} | valid={out['valid']}] {out['answer']}")


if __name__ == "__main__":
    main()
