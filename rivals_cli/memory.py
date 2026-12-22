"""ACE-style append-and-curate cross-session memory ledger for rivals."""

from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

def default_memory_dir() -> Path:
    """Resolve the default persistent memory directory portably."""
    env_dir = os.environ.get("RIVALS_MEMORY_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    t3_root = Path.home() / ".t3"
    if t3_root.exists():
        return t3_root / "rivals" / "memory"
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local" / "share")
    return base / "rivals" / "memory"


DEFAULT_MEMORY_DIR = default_memory_dir()
VALID_VERDICTS = ("verified", "invalidated", "superseded")

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "in", "into", "is", "it", "of", "on", "or", "should", "that", "the",
        "this", "to", "use", "using", "vs", "we", "with",
    }
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_memory_dir(memory_dir: str | Path | None = None) -> Path:
    """Resolve the persistent memory directory."""
    if memory_dir is not None:
        return Path(memory_dir).expanduser().resolve()
    return default_memory_dir()


def _ledger_path(memory_dir: str | Path | None = None) -> Path:
    return resolve_memory_dir(memory_dir) / "ledger.jsonl"


@contextmanager
def _memory_lock(memory_dir: str | Path | None = None) -> Iterator[None]:
    base = resolve_memory_dir(memory_dir)
    base.mkdir(parents=True, exist_ok=True)
    lock_path = base / ".ledger.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    corrupt: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            corrupt.append(line)
            continue
        if not isinstance(parsed, dict):
            corrupt.append(line)
            continue
        records.append(parsed)
    if corrupt:
        quarantine = path.with_name("ledger.corrupt.jsonl")
        with quarantine.open("a", encoding="utf-8") as qfh:
            for bad in corrupt:
                qfh.write(bad + "\n")
    return records


def _write_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(rec, sort_keys=False) + "\n" for rec in records)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9_.-]*", text.lower())
    return {tok for tok in tokens if len(tok) >= 2 and tok not in _STOPWORDS}


def append_memory(
    *,
    topic: str,
    decision: str,
    project: str | None = None,
    domain: str = "technical",
    tags: list[str] | None = None,
    rejected: list[str] | None = None,
    assumptions: list[str] | None = None,
    run_dir: str | None = None,
    models_used: list[str] | None = None,
    memory_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Append a structured decision record to the append-and-curate JSONL ledger."""
    if not topic.strip():
        raise ValueError("Memory topic must be non-empty.")
    if not decision.strip():
        raise ValueError("Memory decision must be non-empty.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    mem_id = f"mem-{stamp}-{secrets.token_hex(3)}"
    now = _now_iso()
    norm_tags = sorted({t.strip().lower() for t in (tags or []) if t.strip()})
    record: dict[str, Any] = {
        "id": mem_id,
        "created_at": now,
        "updated_at": now,
        "status": "active",
        "project": project.strip() if project else None,
        "domain": domain,
        "topic": topic.strip(),
        "winning_decision": decision.strip(),
        "rejected_alternatives": [r.strip() for r in (rejected or []) if r.strip()],
        "assumptions": [a.strip() for a in (assumptions or []) if a.strip()],
        "tags": norm_tags,
        "run_dir": run_dir,
        "models_used": list(models_used or []),
        "outcomes": [],
    }

    ledger = _ledger_path(memory_dir)
    with _memory_lock(memory_dir):
        with ledger.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    return record


def record_outcome(
    memory_id: str,
    verdict: str,
    note: str,
    *,
    memory_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Append an outcome verdict (verified|invalidated|superseded) to a record."""
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid verdict {verdict!r}; expected one of {VALID_VERDICTS}")
    if not note.strip():
        raise ValueError("Outcome note must be non-empty.")

    ledger = _ledger_path(memory_dir)
    with _memory_lock(memory_dir):
        records = _load_records(ledger)
        found: dict[str, Any] | None = None
        now = _now_iso()
        for rec in records:
            if rec.get("id") == memory_id:
                rec.setdefault("outcomes", []).append(
                    {"at": now, "verdict": verdict, "note": note.strip()}
                )
                rec["status"] = verdict
                rec["updated_at"] = now
                found = rec
                break

        if found is None:
            raise KeyError(f"Memory record not found: {memory_id}")

        _write_records(ledger, records)
    return found


def recall_memories(
    query: str,
    *,
    project: str | None = None,
    tags: list[str] | None = None,
    limit: int = 5,
    memory_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top matching memories using token overlap + project/tag boosts."""
    ledger = _ledger_path(memory_dir)
    records = _load_records(ledger)
    if not records:
        return []

    q_tokens = _tokenize(query)
    q_tags = {t.strip().lower() for t in (tags or []) if t.strip()}
    q_project = project.strip().lower() if project else None

    scored: list[tuple[float, str, dict[str, Any]]] = []
    for rec in records:
        searchable_parts = [
            rec.get("topic", ""),
            rec.get("winning_decision", ""),
            " ".join(rec.get("rejected_alternatives") or []),
            " ".join(rec.get("assumptions") or []),
            " ".join(rec.get("tags") or []),
            rec.get("project") or "",
        ]
        doc_tokens = _tokenize(" ".join(searchable_parts))
        overlap = len(q_tokens & doc_tokens)
        score = float(overlap)

        rec_project = (rec.get("project") or "").lower()
        if q_project and rec_project == q_project:
            score += 3.0

        rec_tags = {t.lower() for t in (rec.get("tags") or [])}
        tag_hits = len(q_tags & rec_tags)
        if tag_hits:
            score += 2.0 * tag_hits

        # Keep invalidated entries discoverable so broken assumptions warn future runs.
        if score > 0 and rec.get("status") == "invalidated":
            score += 1.5
        if score > 0 or (not q_tokens and (q_project or q_tags)):
            enriched = dict(rec)
            enriched["score"] = round(score, 2)
            scored.append((score, rec.get("updated_at") or "", enriched))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[: max(1, limit)]]


def format_recall_markdown(records: list[dict[str, Any]]) -> str:
    """Format recalled memory records as challengeable institutional context."""
    lines = ["## Prior Institutional Memory (Challengeable with New Evidence)"]
    if not records:
        lines.append("")
        lines.append("_No matching prior decisions found in memory ledger._")
        return "\n".join(lines) + "\n"

    for rec in records:
        status = rec.get("status", "active")
        flag = ""
        if status == "invalidated":
            flag = " [WARNING: INVALIDATED — DO NOT REPEAT BLINDLY]"
        elif status == "superseded":
            flag = " [SUPERSEDED]"
        elif status == "verified":
            flag = " [VERIFIED]"

        lines.append("")
        proj = f" · project: `{rec['project']}`" if rec.get("project") else ""
        lines.append(f"### `{rec['id']}` — {rec['topic']} (`{status}`{proj}){flag}")
        lines.append(f"- **Decision:** {rec['winning_decision']}")
        rejected = rec.get("rejected_alternatives") or []
        if rejected:
            lines.append(f"- **Rejected Alternatives:** {'; '.join(rejected)}")
        assumptions = rec.get("assumptions") or []
        if assumptions:
            lines.append(f"- **Recorded Assumptions:** {'; '.join(assumptions)}")
        outcomes = rec.get("outcomes") or []
        if outcomes:
            latest = outcomes[-1]
            lines.append(
                f"- **Latest Outcome (`{latest['verdict']}` @ `{latest['at'][:10]}`):** {latest['note']}"
            )
    return "\n".join(lines) + "\n"
