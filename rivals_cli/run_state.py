"""Filesystem-backed run state management for rivals sessions."""

from __future__ import annotations

import fcntl
import json
import os
import random
import re
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .anonymizer import assign_labels, per_reviewer_order, scrub_identity
from .prompts import (
    render_stage1_prompt,
    render_stage2_redteam_prompt,
    render_stage3_judge_prompt,
    render_wide_match_prompt,
)
from .roster import build_roster, load_roster_config, load_usage_snapshot
from .tournament import (
    DEFAULT_RATING,
    parse_match_verdict,
    schedule_pairwise_round,
    should_early_stop,
    update_elo,
)


def default_run_root() -> Path:
    """Resolve the default run storage root portably."""
    env_root = os.environ.get("RIVALS_RUN_DIR")
    if env_root:
        return Path(env_root).expanduser().resolve()
    t3_root = Path.home() / ".t3"
    if t3_root.exists():
        return t3_root / "scratch" / "rivals"
    xdg_state = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg_state).expanduser() if xdg_state else (Path.home() / ".local" / "state")
    return base / "rivals" / "runs"


DEFAULT_RUN_ROOT = default_run_root()
DOSSIER_WARN_CHARS = 28_000


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(text: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not slug:
        slug = "session"
    return slug[:max_len].rstrip("-") or "session"


@contextmanager
def _run_lock(run_path: Path) -> Iterator[None]:
    lock_path = run_path / ".manifest.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _write_json(path: Path, data: Any, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        if mode is not None:
            os.chmod(tmp_name, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        if mode is not None:
            os.chmod(path, mode)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_run_dir(run_dir: str | Path) -> Path:
    path = Path(run_dir).expanduser().resolve()
    if not (path / "manifest.json").exists():
        raise FileNotFoundError(f"Not a valid rivals run directory (missing manifest.json): {path}")
    return path


def _read_manifest(run_path: Path) -> dict[str, Any]:
    return _read_json(run_path / "manifest.json")


def _write_manifest(run_path: Path, manifest: dict[str, Any]) -> None:
    _write_json(run_path / "manifest.json", manifest)


def _read_dossier(run_path: Path) -> str:
    dossier_path = run_path / "dossier.md"
    if dossier_path.exists():
        return dossier_path.read_text(encoding="utf-8")
    return ""


def _slot_by_id(manifest: dict[str, Any], stage: str, slot_id: str) -> dict[str, Any] | None:
    for entry in manifest["roster"].get(stage, []):
        if entry.get("slot_id") == slot_id:
            return entry
    return None


def _ensure_dir_secure(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def init_run(
    topic: str,
    *,
    mode: str = "standard",
    domain: str = "technical",
    hero: bool = False,
    self_judge: bool = False,
    candidates: int = 6,
    out_dir: str | None = None,
    seed: int | None = None,
    usage_json_path: str | None = None,
    judge_family: str | None = None,
    config_path: str | None = None,
) -> dict[str, Any]:
    """Initialize a new rivals run directory and manifest."""
    if not topic.strip():
        raise ValueError("Topic must be non-empty.")

    config = load_roster_config(config_path)
    snapshot = load_usage_snapshot(usage_json_path)
    roster = build_roster(
        mode=mode,
        domain=domain,
        hero=hero,
        self_judge=self_judge,
        candidates=candidates,
        snapshot=snapshot,
        judge_family=judge_family,
        config=config,
    )

    if out_dir:
        run_path = Path(out_dir).expanduser().resolve()
    else:
        root = default_run_root()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_path = root / f"{stamp}-{_slugify(topic)}"
        suffix = 1
        while run_path.exists():
            run_path = root / f"{stamp}-{_slugify(topic)}-{suffix}"
            suffix += 1

    for sub in (
        "prompts",
        "evidence",
        "stage1_raw",
        "stage1_anon",
        "stage2_raw",
        "matches",
        "stage3",
        "sealed",
    ):
        target = run_path / sub
        if sub == "sealed":
            _ensure_dir_secure(target)
        else:
            target.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "created_at": _now_iso(),
        "run_dir": str(run_path),
        "topic": topic.strip(),
        "mode": mode,
        "domain": domain,
        "hero": hero,
        "self_judge": self_judge,
        "seed": seed,
        "dossier": {"status": "pending", "chars": 0, "reason": None},
        "evidence": [],
        "verification": {"status": "none", "loops": 0, "chars": 0, "reason": None},
        "roster": roster,
        "stage1_recorded": [],
        "anonymized": False,
        "labels": [],
        "stage2_recorded": [],
        "tournament": {
            "rounds": {},
            "ratings": {},
            "standings": [],
            "early_stop_recommended": False,
        }
        if mode == "wide"
        else None,
        "stage3_recorded": False,
        "revealed": False,
    }
    _write_manifest(run_path, manifest)

    return {
        "ok": True,
        "run_dir": str(run_path),
        "mode": mode,
        "domain": domain,
        "hero": hero,
        "self_judge": self_judge,
        "candidates": roster["candidates"],
        "pools": roster["pools"],
        "warnings": roster["warnings"],
        "stage1_slots": [s["slot_id"] for s in roster["stage1"]],
        "stage2_slots": [s["slot_id"] for s in roster["stage2"]],
        "stage3_judge": roster["stage3_judge"],
    }


def record_dossier(
    run_dir: str | Path,
    *,
    content: str | None = None,
    skip: bool = False,
    reason: str | None = None,
) -> dict[str, Any]:
    """Save Stage-0 evidence dossier or mark Stage 0 skipped."""
    run_path = _resolve_run_dir(run_dir)
    with _run_lock(run_path):
        manifest = _read_manifest(run_path)
        warnings: list[str] = []

        if skip:
            note = reason or "Skipped by coordinator"
            (run_path / "dossier.md").write_text(f"_Stage 0 skipped: {note}_\n", encoding="utf-8")
            manifest["dossier"] = {"status": "skipped", "chars": 0, "reason": note}
        else:
            if content is None or not content.strip():
                raise ValueError("Dossier content is empty. Pass --file, --stdin, or --skip --reason.")
            text = content.rstrip() + "\n"
            (run_path / "dossier.md").write_text(text, encoding="utf-8")
            char_count = len(text)
            if char_count > DOSSIER_WARN_CHARS:
                warnings.append(
                    f"Dossier is {char_count} chars (> {DOSSIER_WARN_CHARS}); consider tightening to keep rival contexts sharp."
                )
            manifest["dossier"] = {"status": "recorded", "chars": char_count, "reason": None}

        _write_manifest(run_path, manifest)
    return {
        "ok": True,
        "run_dir": str(run_path),
        "dossier": manifest["dossier"],
        "warnings": warnings,
    }


def _sanitize_evidence_name(name: str) -> str:
    raw = name.strip()
    if not raw:
        raise ValueError("Evidence name must be non-empty.")
    if "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"Invalid evidence name {name!r}: path separators and '..' are forbidden.")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-.")
    if not safe:
        raise ValueError(f"Invalid evidence name {name!r}: no usable filename characters.")
    if "." not in safe:
        safe += ".md"
    return safe


def add_evidence(
    run_dir: str | Path,
    *,
    name: str,
    summary: str,
    content: str,
) -> dict[str, Any]:
    """Store a bulky primary artifact inside <run_dir>/evidence/ for just-in-time pull."""
    if not content.strip():
        raise ValueError("Evidence content cannot be empty.")
    if not summary.strip():
        raise ValueError("Evidence summary must be non-empty.")

    run_path = _resolve_run_dir(run_dir)
    safe_name = _sanitize_evidence_name(name)
    ev_dir = (run_path / "evidence").resolve()
    ev_dir.mkdir(parents=True, exist_ok=True)
    target = (ev_dir / safe_name).resolve()
    if target.parent != ev_dir:
        raise ValueError(f"Evidence path escapes evidence directory: {name!r}")

    text = content.rstrip() + "\n"
    with _run_lock(run_path):
        manifest = _read_manifest(run_path)
        target.write_text(text, encoding="utf-8")
        entry = {
            "name": safe_name,
            "path": str(target),
            "chars": len(text),
            "summary": summary.strip(),
            "added_at": _now_iso(),
        }

        evidence_list: list[dict[str, Any]] = list(manifest.get("evidence") or [])
        evidence_list = [item for item in evidence_list if item.get("name") != safe_name]
        evidence_list.append(entry)
        manifest["evidence"] = evidence_list
        _write_manifest(run_path, manifest)

    return {
        "ok": True,
        "run_dir": str(run_path),
        "evidence": entry,
        "evidence_count": len(evidence_list),
    }


def record_verification(
    run_dir: str | Path,
    *,
    content: str | None = None,
    skip: bool = False,
    reason: str | None = None,
) -> dict[str, Any]:
    """Record the bounded Stage 2.5 grounded verification addendum (max 1 loop)."""
    run_path = _resolve_run_dir(run_dir)
    with _run_lock(run_path):
        manifest = _read_manifest(run_path)
        current = manifest.get("verification") or {"status": "none", "loops": 0, "chars": 0, "reason": None}
        if int(current.get("loops", 0)) >= 1:
            raise ValueError(
                "Stage 2.5 verification loop cap reached (max 1 pass per run). "
                "Proceed to `rivals judge-pack`."
            )

        if skip:
            note = reason or "No disputed factual claims required probing."
            verification = {
                "status": "skipped",
                "loops": 1,
                "chars": 0,
                "reason": note,
                "recorded_at": _now_iso(),
            }
        else:
            if content is None or not content.strip():
                raise ValueError("Verification content is empty. Pass --file, --stdin, or --skip --reason.")
            text = content.rstrip() + "\n"
            ver_path = run_path / "stage2_verification.md"
            ver_path.write_text(text, encoding="utf-8")
            verification = {
                "status": "recorded",
                "loops": 1,
                "chars": len(text),
                "reason": None,
                "path": str(ver_path),
                "recorded_at": _now_iso(),
            }

        manifest["verification"] = verification
        _write_manifest(run_path, manifest)
    return {
        "ok": True,
        "run_dir": str(run_path),
        "verification": verification,
    }


def generate_stage1_prompts(run_dir: str | Path) -> dict[str, Any]:
    """Render Stage-1 blind proposal prompts for every roster slot."""
    run_path = _resolve_run_dir(run_dir)
    manifest = _read_manifest(run_path)
    dossier_text = _read_dossier(run_path)
    evidence_index = manifest.get("evidence") or []
    research_cmd = manifest["roster"].get("research_command")
    prompts_dir = run_path / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)

    dispatches: list[dict[str, Any]] = []
    for slot in manifest["roster"]["stage1"]:
        slot_id = slot["slot_id"]
        prompt_text = render_stage1_prompt(
            manifest["topic"],
            manifest["domain"],
            dossier_text,
            lens=slot.get("lens"),
            evidence_index=evidence_index,
            research_command=research_cmd,
        )
        prompt_path = prompts_dir / f"stage1_{slot_id}.md"
        prompt_path.write_text(prompt_text, encoding="utf-8")
        dispatches.append(
            {
                "slot_id": slot_id,
                "family": slot["family"],
                "providerInstanceId": slot["providerInstanceId"],
                "model": slot["model"],
                "options": slot["options"],
                "lens": slot.get("lens"),
                "degraded": slot.get("degraded", False),
                "prompt_path": str(prompt_path),
            }
        )

    return {
        "ok": True,
        "run_dir": str(run_path),
        "stage": 1,
        "dispatches": dispatches,
    }


def _find_match_record(manifest: dict[str, Any], match_id: str) -> tuple[str, dict[str, Any]] | tuple[None, None]:
    tournament = manifest.get("tournament")
    if not tournament:
        return None, None
    for round_key, round_data in tournament.get("rounds", {}).items():
        for match in round_data.get("matches", []):
            if match["match_id"] == match_id:
                return round_key, match
    return None, None


def record_artifact(
    run_dir: str | Path,
    *,
    stage: str,
    item_id: str,
    content: str,
) -> dict[str, Any]:
    """Record a Stage 1, Stage 2, match, or Stage 3 artifact."""
    if not content.strip():
        raise ValueError("Recorded content cannot be empty.")

    run_path = _resolve_run_dir(run_dir)
    text = content.rstrip() + "\n"

    with _run_lock(run_path):
        manifest = _read_manifest(run_path)

        if stage == "1":
            if _slot_by_id(manifest, "stage1", item_id) is None:
                valid = [s["slot_id"] for s in manifest["roster"]["stage1"]]
                raise ValueError(f"Unknown Stage-1 slot id {item_id!r}; valid: {valid}")
            out_path = run_path / "stage1_raw" / f"{item_id}.md"
            out_path.write_text(text, encoding="utf-8")
            recorded = set(manifest["stage1_recorded"])
            recorded.add(item_id)
            manifest["stage1_recorded"] = sorted(recorded)
            _write_manifest(run_path, manifest)
            return {"ok": True, "stage": "1", "id": item_id, "path": str(out_path)}

        if stage == "2":
            if _slot_by_id(manifest, "stage2", item_id) is None:
                valid = [s["slot_id"] for s in manifest["roster"]["stage2"]]
                raise ValueError(f"Unknown Stage-2 slot id {item_id!r}; valid: {valid}")
            out_path = run_path / "stage2_raw" / f"{item_id}.md"
            out_path.write_text(text, encoding="utf-8")
            recorded = set(manifest["stage2_recorded"])
            recorded.add(item_id)
            manifest["stage2_recorded"] = sorted(recorded)
            _write_manifest(run_path, manifest)
            return {"ok": True, "stage": "2", "id": item_id, "path": str(out_path)}

        if stage == "match":
            round_key, match = _find_match_record(manifest, item_id)
            if match is None or round_key is None:
                raise ValueError(f"Unknown match id {item_id!r}. Run anonymize / elo-update --next-round first.")
            verdict = parse_match_verdict(text, (match["label_a"], match["label_b"]))
            out_path = run_path / "matches" / f"{item_id}.md"
            out_path.write_text(text, encoding="utf-8")
            match["recorded"] = True
            match["verdict"] = verdict
            match["transcript_path"] = str(out_path)
            _write_manifest(run_path, manifest)
            return {
                "ok": True,
                "stage": "match",
                "id": item_id,
                "round": int(round_key),
                "verdict": verdict,
                "path": str(out_path),
            }

        if stage == "3":
            out_path = run_path / "stage3" / "verdict.md"
            out_path.write_text(text, encoding="utf-8")
            manifest["stage3_recorded"] = True
            _write_manifest(run_path, manifest)
            return {"ok": True, "stage": "3", "id": item_id, "path": str(out_path)}

    raise ValueError(f"Invalid stage {stage!r}; expected one of: 1, 2, match, 3")


def _render_wide_round_dispatches(
    run_path: Path,
    manifest: dict[str, Any],
    round_num: int,
    matches: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    dossier_text = _read_dossier(run_path)
    evidence_index = manifest.get("evidence") or []
    judge_pool = manifest["roster"]["stage2"]
    prompts_dir = run_path / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    dispatches: list[dict[str, Any]] = []

    for idx, match in enumerate(matches):
        lbl_a = match["label_a"]
        lbl_b = match["label_b"]
        text_a = (run_path / "stage1_anon" / f"proposal_{lbl_a}.md").read_text(encoding="utf-8")
        text_b = (run_path / "stage1_anon" / f"proposal_{lbl_b}.md").read_text(encoding="utf-8")
        prompt_text = render_wide_match_prompt(
            manifest["topic"],
            manifest["domain"],
            dossier_text,
            lbl_a,
            text_a,
            lbl_b,
            text_b,
            evidence_index=evidence_index,
        )
        prompt_path = prompts_dir / f"match_{match['match_id']}.md"
        prompt_path.write_text(prompt_text, encoding="utf-8")
        judge_slot = judge_pool[idx % len(judge_pool)]
        match["prompt_path"] = str(prompt_path)
        match["judge_slot_id"] = judge_slot["slot_id"]
        match["recorded"] = False
        dispatches.append(
            {
                "match_id": match["match_id"],
                "round": round_num,
                "label_a": lbl_a,
                "label_b": lbl_b,
                "judge_slot_id": judge_slot["slot_id"],
                "providerInstanceId": judge_slot["providerInstanceId"],
                "model": judge_slot["model"],
                "options": judge_slot["options"],
                "prompt_path": str(prompt_path),
            }
        )
    return dispatches


def anonymize_stage1(
    run_dir: str | Path,
    *,
    seed: int | None = None,
    allow_partial: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Scrub, shuffle, seal attribution key (0600), and emit Stage-2 or Round-1 match prompts."""
    run_path = _resolve_run_dir(run_dir)
    with _run_lock(run_path):
        manifest = _read_manifest(run_path)
        has_downstream = bool(manifest.get("stage2_recorded"))
        tournament = manifest.get("tournament")
        if tournament:
            for r_val in (tournament.get("rounds") or {}).values():
                if any(m.get("recorded") for m in (r_val.get("matches") or [])):
                    has_downstream = True
                    break
        if manifest.get("anonymized") and has_downstream:
            if not force:
                raise ValueError(
                    "Stage 2 or match artifacts already exist; refusing to re-anonymize and misalign labels. Pass --force to reset Stage 2."
                )
            manifest["stage2_recorded"] = []
            for stale_s2 in (run_path / "stage2_raw").glob("*.md"):
                stale_s2.unlink()
            for stale_match in (run_path / "matches").glob("*.md"):
                stale_match.unlink()

        expected_slots = [s["slot_id"] for s in manifest["roster"]["stage1"]]
        recorded_set = set(manifest["stage1_recorded"])
        missing = [sid for sid in expected_slots if sid not in recorded_set]
        if missing and not allow_partial:
            raise ValueError(
                f"Missing Stage-1 recordings for: {missing}. Record them first or pass --allow-partial."
            )
        active_slots = [sid for sid in expected_slots if sid in recorded_set]
        if len(active_slots) < 2:
            raise ValueError(f"Need at least 2 recorded Stage-1 proposals to anonymize; got {len(active_slots)}.")

        effective_seed = seed if seed is not None else manifest.get("seed")
        label_pairs = assign_labels(active_slots, seed=effective_seed)

        # Clean stale anonymous proposals if re-run.
        anon_dir = run_path / "stage1_anon"
        anon_dir.mkdir(parents=True, exist_ok=True)
        for old_file in anon_dir.glob("proposal_*.md"):
            old_file.unlink()

        sealed_map: dict[str, dict[str, Any]] = {}
        scrub_summary: dict[str, int] = {}
        anon_texts: dict[str, str] = {}

        for label, slot_id in label_pairs:
            raw_path = run_path / "stage1_raw" / f"{slot_id}.md"
            raw_text = raw_path.read_text(encoding="utf-8")
            cleaned, count = scrub_identity(raw_text)
            anon_path = anon_dir / f"proposal_{label}.md"
            anon_path.write_text(cleaned, encoding="utf-8")
            anon_texts[label] = cleaned
            scrub_summary[label] = count
            slot_meta = _slot_by_id(manifest, "stage1", slot_id) or {}
            sealed_map[label] = {
                "slot_id": slot_id,
                "family": slot_meta.get("family"),
                "requested_family": slot_meta.get("requested_family", slot_meta.get("family")),
                "providerInstanceId": slot_meta.get("providerInstanceId"),
                "model": slot_meta.get("model"),
                "options": slot_meta.get("options"),
                "lens": slot_meta.get("lens"),
                "degraded": slot_meta.get("degraded", False),
                "scrub_count": count,
            }

        sealed_dir = run_path / "sealed"
        _ensure_dir_secure(sealed_dir)
        key_payload = {
            "sealed_at": _now_iso(),
            "seed": effective_seed,
            "labels": sealed_map,
        }
        _write_json(sealed_dir / "key.json", key_payload, mode=0o600)

        labels_only = [label for label, _ in label_pairs]
        manifest["anonymized"] = True
        manifest["labels"] = labels_only

        dossier_text = _read_dossier(run_path)
        evidence_index = manifest.get("evidence") or []
        dispatches: list[dict[str, Any]] = []

        if manifest["mode"] == "wide":
            matches = schedule_pairwise_round(
                labels_only,
                round_num=1,
                previous_pairs=set(),
                seed=effective_seed,
            )
            dispatches = _render_wide_round_dispatches(run_path, manifest, 1, matches)
            manifest["tournament"] = {
                "rounds": {"1": {"matches": matches, "completed": False}},
                "ratings": {lbl: DEFAULT_RATING for lbl in labels_only},
                "standings": [
                    {"label": lbl, "rating": DEFAULT_RATING, "wins": 0, "losses": 0, "matches": 0}
                    for lbl in labels_only
                ],
                "early_stop_recommended": False,
            }
            next_stage = "match"
        else:
            prompts_dir = run_path / "prompts"
            prompts_dir.mkdir(parents=True, exist_ok=True)
            for idx, rt_slot in enumerate(manifest["roster"]["stage2"]):
                order = per_reviewer_order(labels_only, idx, seed=effective_seed)
                ordered_proposals = [(lbl, anon_texts[lbl]) for lbl in order]
                prompt_text = render_stage2_redteam_prompt(
                    manifest["topic"],
                    manifest["domain"],
                    dossier_text,
                    ordered_proposals,
                    evidence_index=evidence_index,
                )
                prompt_path = prompts_dir / f"stage2_{rt_slot['slot_id']}.md"
                prompt_path.write_text(prompt_text, encoding="utf-8")
                dispatches.append(
                    {
                        "slot_id": rt_slot["slot_id"],
                        "family": rt_slot["family"],
                        "providerInstanceId": rt_slot["providerInstanceId"],
                        "model": rt_slot["model"],
                        "options": rt_slot["options"],
                        "presentation_order": order,
                        "degraded": rt_slot.get("degraded", False),
                        "prompt_path": str(prompt_path),
                    }
                )
            next_stage = "2"

        _write_manifest(run_path, manifest)

    # IMPORTANT: Never return sealed_map / real model mapping from anonymize!
    return {
        "ok": True,
        "run_dir": str(run_path),
        "labels": labels_only,
        "scrub_counts": scrub_summary,
        "sealed_key_written": True,
        "next_stage": next_stage,
        "dispatches": dispatches,
    }


def elo_update_run(
    run_dir: str | Path,
    *,
    round_num: int = 1,
    next_round: bool = False,
    seed: int | None = None,
) -> dict[str, Any]:
    """Recompute cumulative Elo ratings for --wide and optionally schedule next round."""
    run_path = _resolve_run_dir(run_dir)
    with _run_lock(run_path):
        manifest = _read_manifest(run_path)
        if manifest["mode"] != "wide" or not manifest.get("tournament"):
            raise ValueError("elo-update is only available for --mode wide runs.")

        tournament = manifest["tournament"]
        rounds = tournament["rounds"]
        round_key = str(round_num)
        if round_key not in rounds:
            raise ValueError(f"Round {round_num} does not exist in this tournament.")

        later_recorded = [
            int(rk)
            for rk, r_val in rounds.items()
            if int(rk) > round_num and any(m.get("recorded") for m in (r_val.get("matches") or []))
        ]
        if later_recorded:
            raise ValueError(
                f"Cannot re-run elo-update for round {round_num}: later round(s) {sorted(later_recorded)} already have recorded matches."
            )

        round_matches = rounds[round_key]["matches"]
        missing = [m["match_id"] for m in round_matches if not m.get("recorded")]
        if missing:
            raise ValueError(f"Round {round_num} has unrecorded matches: {missing}")

        # Replay all completed matches up to round_num idempotently from DEFAULT_RATING.
        replay_matches: list[dict[str, Any]] = []
        previous_pairs: set[tuple[str, str]] = set()
        for r_num in sorted(int(k) for k in rounds.keys()):
            if r_num > round_num:
                break
            for m in rounds[str(r_num)]["matches"]:
                if m.get("recorded") and m.get("verdict"):
                    replay_matches.append(m["verdict"])
                    previous_pairs.add((m["pair"][0], m["pair"][1]))

        initial_ratings = {lbl: DEFAULT_RATING for lbl in manifest["labels"]}
        updated_ratings, standings = update_elo(initial_ratings, replay_matches)
        rounds[round_key]["completed"] = True
        early_stop = should_early_stop(standings, round_num)
        tournament["ratings"] = updated_ratings
        tournament["standings"] = standings
        tournament["early_stop_recommended"] = early_stop

        next_dispatches: list[dict[str, Any]] = []
        next_round_num = round_num + 1
        if next_round and round_num < 2:
            effective_seed = seed if seed is not None else manifest.get("seed")
            if effective_seed is not None:
                effective_seed = effective_seed + next_round_num * 97
            new_matches = schedule_pairwise_round(
                manifest["labels"],
                round_num=next_round_num,
                previous_pairs=previous_pairs,
                ratings=updated_ratings,
                seed=effective_seed,
            )
            if new_matches:
                next_dispatches = _render_wide_round_dispatches(
                    run_path, manifest, next_round_num, new_matches
                )
                rounds[str(next_round_num)] = {"matches": new_matches, "completed": False}
            else:
                early_stop = True
                tournament["early_stop_recommended"] = True

        _write_manifest(run_path, manifest)
    result: dict[str, Any] = {
        "ok": True,
        "run_dir": str(run_path),
        "round": round_num,
        "standings": standings,
        "early_stop_recommended": early_stop,
    }
    if next_round:
        result["next_round"] = next_round_num if next_dispatches else None
        result["dispatches"] = next_dispatches
    return result


def pack_judge_prompt(
    run_dir: str | Path,
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Pack unedited Stage-1 anonymous proposals and Stage-2 critiques/matches for Stage 3."""
    run_path = _resolve_run_dir(run_dir)
    manifest = _read_manifest(run_path)
    if not manifest.get("anonymized"):
        raise ValueError("Run has not been anonymized yet. Execute `rivals anonymize` first.")

    dossier_text = _read_dossier(run_path)
    evidence_index = manifest.get("evidence") or []
    verification_meta = manifest.get("verification") or {}
    verification_text = ""
    if verification_meta.get("status") == "recorded":
        ver_path = run_path / "stage2_verification.md"
        if ver_path.exists():
            verification_text, _ = scrub_identity(ver_path.read_text(encoding="utf-8"))

    labels: list[str] = list(manifest["labels"])
    rng = random.Random(manifest["seed"]) if manifest.get("seed") is not None else random.SystemRandom()
    shuffled_labels = list(labels)
    rng.shuffle(shuffled_labels)
    anon_proposals = [
        (lbl, (run_path / "stage1_anon" / f"proposal_{lbl}.md").read_text(encoding="utf-8"))
        for lbl in shuffled_labels
    ]

    elo_standings: list[dict[str, Any]] | None = None
    worth_preserving: list[dict[str, str]] | None = None
    stage2_artifacts: list[tuple[str, str]] = []

    if manifest["mode"] == "wide":
        tournament = manifest["tournament"]
        elo_standings = tournament["standings"]
        worth_preserving = []
        for r_key in sorted(tournament["rounds"].keys(), key=int):
            for match in tournament["rounds"][r_key]["matches"]:
                if not match.get("recorded"):
                    if not allow_partial:
                        raise ValueError(
                            f"Match {match['match_id']} is not recorded yet. Record it or pass --allow-partial."
                        )
                    continue
                raw_transcript = Path(match["transcript_path"]).read_text(encoding="utf-8")
                transcript, _ = scrub_identity(raw_transcript)
                title = (
                    f"Match {match['match_id']} (Round {r_key}: "
                    f"Proposal {match['label_a']} vs Proposal {match['label_b']})"
                )
                stage2_artifacts.append((title, transcript))
                wp = (match.get("verdict") or {}).get("worth_preserving", "")
                if wp:
                    wp_clean, _ = scrub_identity(wp)
                    worth_preserving.append(
                        {
                            "match_id": match["match_id"],
                            "pair": f"{match['label_a']} vs {match['label_b']}",
                            "text": wp_clean,
                        }
                    )
        if not stage2_artifacts:
            raise ValueError("No recorded matches available to pack for the judge.")
    else:
        expected_s2 = [s["slot_id"] for s in manifest["roster"]["stage2"]]
        recorded_s2 = set(manifest["stage2_recorded"])
        missing_s2 = [sid for sid in expected_s2 if sid not in recorded_s2]
        if missing_s2 and not allow_partial:
            raise ValueError(
                f"Missing Stage-2 recordings for: {missing_s2}. Record them or pass --allow-partial."
            )
        active_s2 = [sid for sid in expected_s2 if sid in recorded_s2]
        if not active_s2:
            raise ValueError("No recorded Stage-2 critiques available to pack for the judge.")
        rng.shuffle(active_s2)
        for idx, sid in enumerate(active_s2, start=1):
            raw_body = (run_path / "stage2_raw" / f"{sid}.md").read_text(encoding="utf-8")
            body, _ = scrub_identity(raw_body)
            stage2_artifacts.append((f"Red-Team Critique {idx}", body))

    judge_prompt = render_stage3_judge_prompt(
        manifest["topic"],
        manifest["domain"],
        dossier_text,
        anon_proposals,
        stage2_artifacts,
        elo_standings=elo_standings,
        worth_preserving_notes=worth_preserving,
        evidence_index=evidence_index,
        verification_text=verification_text,
    )
    prompt_path = run_path / "prompts" / "stage3_judge.md"
    prompt_path.write_text(judge_prompt, encoding="utf-8")

    return {
        "ok": True,
        "run_dir": str(run_path),
        "prompt_path": str(prompt_path),
        "judge": manifest["roster"]["stage3_judge"],
        "proposal_labels": labels,
        "proposal_order": shuffled_labels,
        "stage2_count": len(stage2_artifacts),
    }


def reveal_run(run_dir: str | Path) -> dict[str, Any]:
    """Unseal attribution key, build final_report.md, and return reveal summary."""
    run_path = _resolve_run_dir(run_dir)
    manifest = _read_manifest(run_path)
    key_path = run_path / "sealed" / "key.json"
    if not key_path.exists():
        raise FileNotFoundError(f"Sealed attribution key not found: {key_path}")
    verdict_path = run_path / "stage3" / "verdict.md"
    if not verdict_path.exists():
        raise FileNotFoundError(f"Stage-3 judge verdict not found: {verdict_path}")

    key_data = _read_json(key_path)
    labels_map: dict[str, dict[str, Any]] = key_data["labels"]
    verdict_text = verdict_path.read_text(encoding="utf-8").strip()

    attr_lines = [
        "| Label | Slot | Family | Provider / Model | Lens | Scrubbed |",
        "|:---:|---|---|---|---|:---:|",
    ]
    attribution_rows: list[dict[str, Any]] = []
    for label in sorted(labels_map.keys()):
        entry = labels_map[label]
        lens = entry.get("lens") or "—"
        pm = f"{entry.get('providerInstanceId')}/{entry.get('model')}"
        attr_lines.append(
            f"| **{label}** | `{entry.get('slot_id')}` | {entry.get('family')} | "
            f"`{pm}` | {lens} | {entry.get('scrub_count', 0)} |"
        )
        attribution_rows.append({"label": label, **entry})

    elo_block = ""
    if manifest["mode"] == "wide" and manifest.get("tournament"):
        standings = manifest["tournament"]["standings"]
        elo_lines = [
            "| Rank | Label | Model | Elo | W | L |",
            "|---:|:---:|---|---:|---:|---:|",
        ]
        for rank, row in enumerate(standings, start=1):
            meta = labels_map.get(row["label"], {})
            pm = f"{meta.get('providerInstanceId')}/{meta.get('model')}"
            elo_lines.append(
                f"| {rank} | **{row['label']}** | `{pm}` | {row['rating']:.1f} | "
                f"{row['wins']} | {row['losses']} |"
            )
        elo_block = "## Pairwise Elo Tournament Standings (Unblinded)\n\n" + "\n".join(elo_lines) + "\n\n"

    judge = manifest["roster"]["stage3_judge"]
    judge_str = (
        "coordinator (`--self-judge`)"
        if judge.get("self_judge")
        else f"`{judge.get('providerInstanceId')}/{judge.get('model')}`"
    )
    judge_fam = judge.get("family")
    s1_fams = {entry.get("family") for entry in labels_map.values() if entry.get("family")}
    if judge.get("self_judge"):
        blindness_note = "unblinded (`--self-judge`; coordinator saw raw Stage-1 attribution)"
    elif judge_fam and judge_fam in s1_fams:
        blindness_note = f"label-anonymous (same-family overlap: judge family `{judge_fam}` also competed in Stage 1)"
    else:
        blindness_note = "label-anonymous (cross-family judge)"
    warnings = manifest["roster"].get("warnings") or []
    warnings_block = (
        "\n".join(f"- {w}" for w in warnings) if warnings else "- None (all pools healthy)."
    )

    ver_meta = manifest.get("verification") or {"status": "none", "chars": 0, "reason": None}
    ver_status = ver_meta.get("status", "none")
    if ver_status == "recorded":
        ver_summary = f"`recorded` ({ver_meta.get('chars', 0)} chars)"
    elif ver_status == "skipped":
        reason = ver_meta.get("reason")
        ver_summary = f"`skipped` ({reason})" if reason else "`skipped`"
    else:
        ver_summary = "`skipped` (not run)"

    report = f"""# Rivals Final Report

- **Topic:** {manifest['topic']}
- **Mode:** `{manifest['mode']}` · **Domain:** `{manifest['domain']}` · **Hero:** `{manifest['hero']}`
- **Created:** `{manifest['created_at']}` · **Revealed:** `{_now_iso()}`
- **Stage-3 Judge:** {judge_str}
- **Isolation / Provenance:** {blindness_note}
- **Dossier:** `{manifest['dossier']['status']}` ({manifest['dossier']['chars']} chars)
- **Stage 2.5 Verification:** {ver_summary}

## Unblinded Attribution Table

{chr(10).join(attr_lines)}

{elo_block}## Stage-3 Trajectory Verdict (Verbatim)

{verdict_text}

## Provenance & Roster Notes

- **Run Directory:** `{run_path}`
- **Pool Postures at Init:** `{json.dumps(manifest['roster']['pools'])}`
- **Roster Warnings:**
{warnings_block}
"""
    report_path = run_path / "final_report.md"
    with _run_lock(run_path):
        manifest = _read_manifest(run_path)
        report_path.write_text(report, encoding="utf-8")
        manifest["revealed"] = True
        _write_manifest(run_path, manifest)

    return {
        "ok": True,
        "run_dir": str(run_path),
        "report_path": str(report_path),
        "attribution": attribution_rows,
        "judge": judge,
        "standings": manifest["tournament"]["standings"] if manifest.get("tournament") else None,
    }


def get_status(run_dir: str | Path) -> dict[str, Any]:
    """Return concise run status without exposing sealed attribution key."""
    run_path = _resolve_run_dir(run_dir)
    manifest = _read_manifest(run_path)
    expected_s1 = [s["slot_id"] for s in manifest["roster"]["stage1"]]
    missing_s1 = [sid for sid in expected_s1 if sid not in set(manifest["stage1_recorded"])]

    evidence_list = manifest.get("evidence") or []
    verification = manifest.get("verification") or {"status": "none", "loops": 0, "chars": 0, "reason": None}

    status: dict[str, Any] = {
        "ok": True,
        "run_dir": str(run_path),
        "topic": manifest["topic"],
        "mode": manifest["mode"],
        "domain": manifest["domain"],
        "hero": manifest["hero"],
        "dossier": manifest["dossier"],
        "evidence_count": len(evidence_list),
        "verification": verification,
        "stage1_recorded": manifest["stage1_recorded"],
        "stage1_missing": missing_s1,
        "anonymized": manifest["anonymized"],
        "stage3_recorded": manifest["stage3_recorded"],
        "revealed": manifest["revealed"],
    }
    stage2_complete = False
    if manifest["mode"] == "wide" and manifest.get("tournament"):
        rounds_summary = {}
        all_rounds_done = len(manifest["tournament"]["rounds"]) > 0
        for r_key, r_val in manifest["tournament"]["rounds"].items():
            total = len(r_val["matches"])
            done = sum(1 for m in r_val["matches"] if m.get("recorded"))
            rounds_summary[r_key] = {
                "recorded": done,
                "total": total,
                "completed": r_val["completed"],
            }
            if not (done == total and total > 0):
                all_rounds_done = False
        status["tournament_rounds"] = rounds_summary
        status["standings"] = manifest["tournament"]["standings"]
        stage2_complete = all_rounds_done
    else:
        expected_s2 = [s["slot_id"] for s in manifest["roster"]["stage2"]]
        missing_s2 = [sid for sid in expected_s2 if sid not in set(manifest["stage2_recorded"])]
        status["stage2_recorded"] = manifest["stage2_recorded"]
        status["stage2_missing"] = missing_s2
        stage2_complete = len(missing_s2) == 0

    if manifest["revealed"]:
        next_action = "done_remember_optional"
    elif manifest["stage3_recorded"]:
        next_action = "reveal"
    elif manifest["anonymized"] and stage2_complete:
        next_action = "verify_or_judge_pack"
    elif manifest["anonymized"]:
        next_action = "stage2_record"
    elif missing_s1 and manifest["dossier"]["status"] == "pending":
        next_action = "record_dossier"
    elif missing_s1:
        next_action = "stage1_prompts_and_record"
    else:
        next_action = "anonymize"
    status["next_action"] = next_action
    return status


def get_run_memory_context(run_dir: str | Path) -> dict[str, Any]:
    """Extract topic, domain, and unblinded model list (if sealed key exists) for remember."""
    run_path = _resolve_run_dir(run_dir)
    manifest = _read_manifest(run_path)
    models_used: list[str] = []
    for entry in manifest["roster"].get("stage1", []):
        pm = f"{entry.get('providerInstanceId')}/{entry.get('model')}"
        if pm not in models_used:
            models_used.append(pm)
    judge = manifest["roster"].get("stage3_judge") or {}
    if judge and not judge.get("self_judge"):
        pm = f"{judge.get('providerInstanceId')}/{judge.get('model')}"
        if pm not in models_used:
            models_used.append(pm)
    return {
        "run_dir": str(run_path),
        "topic": manifest["topic"],
        "domain": manifest["domain"],
        "models_used": models_used,
    }
