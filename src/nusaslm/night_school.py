"""REQ-SLM-010: Night-School SQLite store, per-job router, exam gate, and NusaTilik pre-flight check."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Optional

SENTIMENT_LABELS = frozenset({"bearish", "bullish", "neutral", "positive", "negative"})
PRIORITY_LABELS = frozenset({"high", "medium", "low"})

JOBS: Dict[str, Dict[str, Any]] = {
    "sentiment": {
        "prompt": "Classify financial sentiment (bearish, bullish, neutral): {text}",
        "required": ("sentiment",),
    },
    "priority": {
        "prompt": "Classify market impact priority (high, medium, low): {text}",
        "required": ("priority",),
    },
    "extract": {
        "prompt": "Extract primary asset symbol and numeric value from: {text}",
        "required": ("asset", "value"),
    },
    "brief": {
        "prompt": "Provide a concise 1-2 sentence financial/macro brief for: {text}",
        "required": ("brief",),
    },
}


def format_job_prompt(job: str, text: str) -> str:
    """Format a user prompt for a known Night-School job."""
    if job not in JOBS:
        raise ValueError(f"Unknown job: {job}")
    return JOBS[job]["prompt"].format(text=text.strip())


def is_valid_answer(job: str, text: str, answer: Optional[Dict[str, Any]]) -> bool:
    """Validate structured answer format and grounded extraction against source text."""
    if job not in JOBS or not isinstance(answer, dict):
        return False
    required = set(JOBS[job]["required"])
    if set(answer.keys()) != required:
        return False

    if job == "sentiment":
        return str(answer["sentiment"]).strip().lower() in SENTIMENT_LABELS
    if job == "priority":
        return str(answer["priority"]).strip().lower() in PRIORITY_LABELS
    if job == "extract":
        asset = str(answer["asset"]).strip()
        value = str(answer["value"]).strip()
        if not asset or not value:
            return False
        text_lower = text.lower()
        return asset.lower() in text_lower and value.lower() in text_lower
    # brief
    brief = str(answer["brief"]).strip()
    return len(brief) >= 12


def verify_gguf_with_nusatilik(gguf_path: Path, nusatilik_bin: Optional[str] = None) -> Dict[str, Any]:
    """Run static pre-flight security check via NusaTilik CLI if available."""
    binary = nusatilik_bin or shutil.which("nusatilik")
    if not binary:
        return {"checked": False, "passed": True, "reason": "nusatilik binary not found on PATH"}
    proc = subprocess.run(
        [binary, "scan", str(gguf_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return {
        "checked": True,
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "output": proc.stdout.strip() or proc.stderr.strip(),
    }


class NightSchoolStore:
    """SQLite persistence for Night-School request logs, held-out exams, and per-job routing."""

    def __init__(self, db_path: Path | str, held_out_every: int = 3) -> None:
        if held_out_every < 2:
            raise ValueError("held_out_every must be >= 2")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.held_out_every = held_out_every
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS routes (
                    job TEXT PRIMARY KEY,
                    owner TEXT NOT NULL DEFAULT 'teacher',
                    last_exam_acc REAL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job TEXT NOT NULL,
                    text TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    answer_json TEXT NOT NULL,
                    valid INTEGER NOT NULL,
                    is_held_out INTEGER NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS exams (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job TEXT NOT NULL,
                    n_exam INTEGER NOT NULL,
                    accuracy REAL NOT NULL,
                    passed INTEGER NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            for job in JOBS:
                conn.execute(
                    "INSERT OR IGNORE INTO routes (job, owner) VALUES (?, 'teacher')",
                    (job,),
                )

    def get_owner(self, job: str) -> str:
        """Return current route owner ('teacher' or 'local') for a job."""
        if job not in JOBS:
            raise ValueError(f"Unknown job: {job}")
        with self._connect() as conn:
            row = conn.execute("SELECT owner FROM routes WHERE job = ?", (job,)).fetchone()
        return row[0] if row else "teacher"

    def set_owner(self, job: str, owner: str, exam_acc: Optional[float] = None) -> None:
        """Update route owner for a job."""
        if owner not in ("teacher", "local"):
            raise ValueError("owner must be 'teacher' or 'local'")
        with self._connect() as conn:
            conn.execute(
                "UPDATE routes SET owner = ?, last_exam_acc = ?, updated_at = CURRENT_TIMESTAMP WHERE job = ?",
                (owner, exam_acc, job),
            )

    def log_interaction(
        self,
        job: str,
        text: str,
        owner: str,
        answer: Dict[str, Any],
        valid: bool,
    ) -> int:
        """Persist one interaction and deterministically mark 1/held_out_every valid teacher rows as held-out."""
        with self._connect() as conn:
            is_held_out = 0
            if owner == "teacher" and valid:
                cnt = conn.execute(
                    "SELECT COUNT(*) FROM requests WHERE job = ? AND owner = 'teacher' AND valid = 1",
                    (job,),
                ).fetchone()[0]
                is_held_out = 1 if ((cnt + 1) % self.held_out_every == 0) else 0
            cur = conn.execute(
                """
                INSERT INTO requests (job, text, owner, answer_json, valid, is_held_out)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job, text, owner, json.dumps(answer, ensure_ascii=False), int(valid), is_held_out),
            )
            return int(cur.lastrowid)

    def export_train_jsonl(self, out_path: Path | str) -> int:
        """Export non-held-out valid teacher answers as <|user|> / <|assistant|> JSONL lines."""
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT job, text, answer_json FROM requests
                WHERE owner = 'teacher' AND valid = 1 AND is_held_out = 0
                ORDER BY id ASC
                """
            ).fetchall()

        count = 0
        with dst.open("w", encoding="utf-8") as f:
            for job, text, ans_json in rows:
                prompt = format_job_prompt(job, text)
                ans_obj = json.loads(ans_json)
                ans_str = ans_obj[job] if len(ans_obj) == 1 and job in ans_obj else json.dumps(ans_obj)
                rec = {
                    "job": job,
                    "prompt": prompt,
                    "answer": str(ans_str),
                    "text": f"<|user|> {prompt} <|assistant|> {ans_str}",
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
        return count

    def evaluate_job_exam(
        self,
        job: str,
        student_fn: Callable[[str, str], Dict[str, Any]],
        pass_mark: float = 0.9,
        min_exam: int = 10,
    ) -> Dict[str, Any]:
        """Run held-out exam on a job and promote owner to 'local' when score >= pass_mark."""
        if job not in JOBS:
            raise ValueError(f"Unknown job: {job}")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT text, answer_json FROM requests
                WHERE job = ? AND owner = 'teacher' AND valid = 1 AND is_held_out = 1
                ORDER BY id ASC
                """,
                (job,),
            ).fetchall()

        n_exam = len(rows)
        if n_exam < min_exam:
            return {"job": job, "n_exam": n_exam, "accuracy": 0.0, "passed": False, "reason": "insufficient_exam_rows"}

        correct = 0
        for text, gold_json in rows:
            gold = json.loads(gold_json)
            pred = student_fn(job, text)
            if pred == gold:
                correct += 1

        accuracy = correct / n_exam
        passed = accuracy >= pass_mark
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO exams (job, n_exam, accuracy, passed) VALUES (?, ?, ?, ?)",
                (job, n_exam, accuracy, int(passed)),
            )
        if passed:
            self.set_owner(job, "local", exam_acc=accuracy)
        return {"job": job, "n_exam": n_exam, "accuracy": accuracy, "passed": passed}


class NightSchoolRouter:
    """Routes each job to local SLM once graduated, otherwise falls back to teacher and logs examples."""

    def __init__(
        self,
        store: NightSchoolStore,
        teacher_fn: Callable[[str, str], Dict[str, Any]],
        student_fn: Callable[[str, str], Dict[str, Any]],
    ) -> None:
        self.store = store
        self.teacher_fn = teacher_fn
        self.student_fn = student_fn

    def handle(self, job: str, text: str) -> Dict[str, Any]:
        """Route request to current job owner, validate, and log."""
        owner = self.store.get_owner(job)
        fn = self.student_fn if owner == "local" else self.teacher_fn
        answer = fn(job, text)
        valid = is_valid_answer(job, text, answer)
        self.store.log_interaction(job, text, owner, answer if isinstance(answer, dict) else {}, valid)
        return {"job": job, "owner": owner, "answer": answer, "valid": valid}
