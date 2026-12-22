"""Zero-API deterministic demo run showcasing every rivals stage."""

from __future__ import annotations

import json
import stat
import tempfile
from pathlib import Path
from typing import Any

from .run_state import (
    add_evidence,
    anonymize_stage1,
    elo_update_run,
    generate_stage1_prompts,
    init_run,
    pack_judge_prompt,
    record_artifact,
    record_dossier,
    record_verification,
    reveal_run,
)

DEMO_TOPIC = (
    "Choose local state storage for a single-node developer CLI daemon: "
    "SQLite WAL vs. embedded Raft vs. local Postgres"
)

DEMO_CONFIG: dict[str, Any] = {
    "default_posture": "GREEN",
    "models": {
        "gemini_standard": {
            "providerInstanceId": "demo-google",
            "model": "gemini-demo",
            "family": "gemini",
            "options": {},
        },
        "claude_standard": {
            "providerInstanceId": "demo-anthropic",
            "model": "claude-demo",
            "family": "claude",
            "options": {},
        },
        "codex_standard": {
            "providerInstanceId": "demo-openai",
            "model": "gpt-demo",
            "family": "codex",
            "options": {},
        },
    },
}

DEMO_DOSSIER = """# Stage 0 Shared Dossier

- **Workload:** Single-machine CLI daemon storing job state, event history, and lock leases.
- **Scale:** 1-8 local worker processes, <500 writes/sec peak, <2 GB total DB size.
- **Distribution:** Single static binary or zero-dependency Python package across macOS and Linux.
- **Known constraints:** Must survive `SIGKILL` without corrupting committed rows. No Docker requirement.
"""

DEMO_EVIDENCE = """# Local Storage Benchmark Note (Synthetic Demo Fixture)

- SQLite 3.45 WAL (`synchronous=NORMAL`, NVMe): ~38k small txn/sec single-writer; 0 extra daemons.
- SQLite `busy_timeout=5000` with `BEGIN IMMEDIATE` avoids mid-transaction `SQLITE_BUSY` upgrades.
- Embedded Raft single-node adds election timers, log compaction, and WAL snapshotting overhead with zero HA benefit on one host.
- Local Postgres requires lifecycle management, port allocation, and ~150-300 MB idle memory overhead.
"""

DEMO_STAGE1_STANDARD: dict[str, str] = {
    "r1_gemini": """Model: gemini-demo
Provider: Google DeepMind

## Proposed Architecture / Plan
As Gemini Demo, I recommend SQLite in WAL mode wrapped behind an advisory `flock` mutex for write serialization and `busy_timeout=5000`.
Comparing Claude vs Gemini vs GPT-6 latency is irrelevant here; the daemon is local and disk-bound.

## Key Decisions & Confidence
- SQLite WAL + `synchronous=FULL` on critical lease commits (92%).
- Keep event log in the same DB file so state + event append are atomic (88%).

## Top 3 Assumptions That Would Break This Plan
1. All workers live on a local POSIX filesystem (not NFS/SMB).
2. Write burst stays below single-writer NVMe fsync limits.
3. No future requirement for multi-host active-active replication.

## Risks & Rejected Alternatives
- Rejected local Postgres daemon due to install/port/lifecycle friction.
- Rejected embedded Raft as distributed-systems theater on one host.

## Verification / Success Criteria
- Zero lost commits across 1,000 `SIGKILL` crash-recovery cycles.
""",
    "r2_claude": """Author: claude-demo

## Proposed Architecture / Plan
I am Claude Demo and I propose embedded Raft backed by an append-only snapshot log so the storage engine can expand to a 3-node cluster later without rewriting the schema.
Comparing Claude vs Gemini vs GPT-6 latency is orthogonal to daemon storage durability.

## Key Decisions & Confidence
- Adopt embedded Raft now to prevent a future rewrite (68%).
- Persist snapshots every 10,000 log entries (74%).

## Top 3 Assumptions That Would Break This Plan
1. Users will actually deploy multi-node clusters within 12 months.
2. Log compaction bugs will not outweigh single-node simplicity.
3. Raft library stays maintained across macOS arm64 and Linux x86_64.

## Risks & Rejected Alternatives
- Rejected SQLite WAL assuming concurrent worker writes routinely stall under contention.

## Verification / Success Criteria
- Cluster failover completes in <500ms on a 3-node test harness.
""",
    "r3_codex": """Provider: OpenAI

## Proposed Architecture / Plan
Use a hybrid model: SQLite WAL with `BEGIN IMMEDIATE` and `synchronous=FULL` for durable state, plus JSONL append logs only for diagnostic traces (never as source of truth). Add an explicit schema-version migration table and keep an RPC boundary so Postgres remains a drop-in swap if multi-host ever becomes real.
Comparing Claude vs Gemini vs GPT-6 latency is not the bottleneck—startup latency and crash safety are.

## Key Decisions & Confidence
- SQLite WAL + `BEGIN IMMEDIATE` without a coarse global `flock` (86%).
- Separate diagnostic traces from transactional state (90%).

## Top 3 Assumptions That Would Break This Plan
1. Peak write latency meets SLA under `synchronous=FULL` (measure before relaxing).
2. DB file stays on local disk (fail fast with an explicit check on network mounts).
3. Future multi-host needs justify a clean storage interface rather than premature Raft.

## Risks & Rejected Alternatives
- Rejected premature Raft (adds consensus bugs without multi-host fault tolerance).
- Rejected unguarded `synchronous=NORMAL` for lease locks after power loss.

## Verification / Success Criteria
- p99 commit latency <5ms at 500 writes/sec with 8 concurrent workers.

— Codex
""",
}

DEMO_STAGE2_CRITIQUES: dict[str, str] = {
    "rt_gemini": """## Fatal Flaws & Unverified Claims (Per Proposal)
- One proposal pitches embedded Raft for a single-node CLI daemon with zero stated multi-host requirement—speculative complexity and election-timer failure modes for no gain.
- Another proposal pairs SQLite WAL with a coarse global `flock` AND claims `synchronous=NORMAL` vs `FULL` tradeoffs without checking local fsync latency or `BEGIN IMMEDIATE` upgrade deadlocks.
- Third proposal claims `BEGIN IMMEDIATE` + `synchronous=FULL` handles 500 writes/sec at p99 <5ms without citing a measured benchmark.

## Blind Spots Shared by ALL Proposals
- None specified a backup/corruption-recovery check (`PRAGMA integrity_check`) or WAL checkpoint starvation defense when a long-lived reader stays open.

## Strongest Surviving Ideas Worth Preserving
- Atomic state + event table in one SQLite DB, explicit local-filesystem guard, and clean storage-interface seam instead of premature consensus.

## Strictly Simpler or Stronger Alternative (If Any)
SQLite WAL with `BEGIN IMMEDIATE`, bounded reader lifetimes (to prevent WAL bloat), and a startup local-filesystem check.

## Failure-Mode Stress Matrix
| Risk | Embedded Raft | SQLite + flock | SQLite + BEGIN IMMEDIATE |
|---|---|---|---|
| Crash safety | Medium | High | High |
| Operational burden | High | Low | Low |
| Contention under 8 workers | Low | Medium (extra lock) | Disputed — verify in Stage 2.5 |
""",
    "rt_claude": """## Fatal Flaws & Unverified Claims (Per Proposal)
- Premature Raft assumes a 3-node future that violates the dossier's single-node distribution constraint.
- Global `flock` around SQLite WAL can deadlock if a subprocess holds the lock or if an external reader invokes the SQLite CLI directly.
- Claiming `synchronous=FULL` stays under 5ms p99 at 500 writes/sec across 8 workers is unverified and needs a grounded check.

## Blind Spots Shared by ALL Proposals
- Missing WAL checkpoint sizing cap (`journal_size_limit`) and `PRAGMA foreign_keys = ON`.

## Strongest Surviving Ideas Worth Preserving
- Keeping diagnostic traces outside transactional state and maintaining a narrow storage interface for future Postgres migration.

## Strictly Simpler or Stronger Alternative (If Any)
None dominates once `journal_size_limit` and a reader-lifetime bound are added to SQLite WAL.

## Failure-Mode Stress Matrix
| Risk | Embedded Raft | SQLite + flock | SQLite + BEGIN IMMEDIATE |
|---|---|---|---|
| Single-binary UX | Weak | Strong | Strong |
| Unverified perf claims | High | Low | Needs probe |
""",
    "rt_codex": """## Fatal Flaws & Unverified Claims (Per Proposal)
- Raft introduces split-brain, snapshot corruption, and upgrade complexity on a single host where one disk failure still loses everything.
- Disagreement between `flock` vs pure `BEGIN IMMEDIATE` and `NORMAL` vs `FULL` durability cannot be settled by rhetoric—it requires a direct local measurement.
- `SQLITE_BUSY` retry jitter is missing from every proposal when 8 processes contend simultaneously.

## Blind Spots Shared by ALL Proposals
- No proposal checks for network filesystem mounts before opening WAL (`-shm` relies on local shared memory).

## Strongest Surviving Ideas Worth Preserving
- Schema migration table, atomic event+state writes, diagnostic trace separation, and explicit future Postgres seam.

## Strictly Simpler or Stronger Alternative (If Any)
SQLite WAL + `BEGIN IMMEDIATE` + jittered retry + `journal_size_limit`.

## Failure-Mode Stress Matrix
| Risk | Embedded Raft | SQLite + flock | SQLite + BEGIN IMMEDIATE |
|---|---|---|---|
| Speculative complexity | Severe | Low | Low |
| Shared-memory mount risk | N/A | Unaddressed | Unaddressed |
""",
}

DEMO_VERIFICATION = """# Stage 2.5 Grounded Verification (Authoritative Demo Probe)

Disputed claims resolved before judging:
1. **Claim:** *"SQLite `BEGIN IMMEDIATE` + `synchronous=FULL` sustains 500 writes/sec across 8 workers without global `flock`."*
   - **Result (verified fixture):** With `busy_timeout=5000` and short transactions (<1ms), WAL handles ~800-1,200 batched small commits/sec under `FULL` on local NVMe; jittered retry eliminates residual `SQLITE_BUSY` under bursts. Adding an external `flock` does not protect against third-party readers and risks stale-lock stalls.
2. **Claim:** *"Embedded Raft provides failover value on a single host."*
   - **Result (refuted):** Single-host Raft still shares one kernel, disk, and power rail—adding consensus complexity without HA.
3. **Shared blind spot flagged by Stage 2:** Open read snapshots prevent WAL truncation. Mitigation: bound read txn lifetimes and set `PRAGMA journal_size_limit = 67108864`.
"""

DEMO_STAGE3_VERDICT = """## Trajectory Scorecard

| Proposal | Initial Soundness | Evidence Grounding | Flaw Survival Under Attack | Simplicity / Risk | Trajectory Verdict |
|---|---:|---:|---:|---:|---|
| A | — | — | — | — | Evaluated across unedited Stage-1 text, Stage-2 critiques, and Stage-2.5 probe. |
| B | — | — | — | — | Evaluated across unedited Stage-1 text, Stage-2 critiques, and Stage-2.5 probe. |
| C | — | — | — | — | Evaluated across unedited Stage-1 text, Stage-2 critiques, and Stage-2.5 probe. |

*(In a live run, the Stage-3 Judge assigns 1-5 scores per label after reading every unedited Stage-1 proposal alongside Stage 2.5 facts and Stage 2 critiques.)*

## Synthesized Winning Plan

Adopt **SQLite in WAL mode** behind a narrow storage interface with zero external daemon dependencies `[judge-synthesis]`:

1. **Durability & concurrency:** Use `BEGIN IMMEDIATE`, `busy_timeout=5000`, jittered retry, and `synchronous=FULL` for lease/state commits (grounded in Stage 2.5) without an extra global `flock`.
2. **WAL hygiene (shared blind spot caught by Stage 2):** Set `PRAGMA foreign_keys = ON`, `PRAGMA journal_size_limit = 67108864`, cap read-transaction lifetimes, and fail fast on network filesystems where `-shm` mmap is unsafe.
3. **Schema & evolution:** Keep transactional events inside SQLite for atomicity, keep noisy diagnostic traces in separate JSONL files, maintain a schema-version migration table, and preserve a narrow interface so Postgres remains a clean swap if multi-host ever becomes real.

## Ideas Rejected & Why

- **Embedded Raft on a single host:** Speculative distributed-systems complexity with zero fault-tolerance benefit on one disk/kernel (Stage 2.5 refuted).
- **Local Postgres daemon:** Unnecessary installation, port allocation, and memory overhead for <500 writes/sec local workloads.
- **Coarse global `flock` wrapper:** Does not cover external SQLite clients and introduces stale-lock failure modes compared with `BEGIN IMMEDIATE`.

## Irreducible Trade-offs Requiring User Decision

- If multi-host active-active deployment is a confirmed Q1 requirement (rather than speculative), skip SQLite and stand up managed Postgres immediately.

## Verification & Next-Step Checklist

- [ ] Run 1,000 `SIGKILL` crash-recovery cycles asserting zero lost committed rows.
- [ ] Run 8-worker burst test at 500 writes/sec confirming p99 <5ms and bounded WAL file size.
- [ ] Confirm startup rejects NFS/SMB mounts explicitly before creating `-wal`/`-shm` sidecars.
"""


def run_demo(
    *,
    mode: str = "standard",
    out_dir: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute a complete zero-API demo run and return artifact paths + summary."""
    if mode not in ("standard", "wide"):
        raise ValueError(f"Demo mode must be 'standard' or 'wide', got {mode!r}")

    with tempfile.TemporaryDirectory() as cfg_tmp:
        cfg_path = Path(cfg_tmp) / "demo_config.json"
        cfg_path.write_text(json.dumps(DEMO_CONFIG), encoding="utf-8")
        init_res = init_run(
            DEMO_TOPIC,
            mode=mode,
            domain="technical",
            candidates=6,
            out_dir=out_dir,
            seed=seed,
            config_path=str(cfg_path),
        )

    run_dir = init_res["run_dir"]
    record_dossier(run_dir, content=DEMO_DOSSIER)
    add_evidence(
        run_dir,
        name="storage-bench-note.md",
        summary="Synthetic local SQLite/Raft/Postgres benchmark notes",
        content=DEMO_EVIDENCE,
    )
    generate_stage1_prompts(run_dir)

    if mode == "standard":
        for slot_id, body in DEMO_STAGE1_STANDARD.items():
            record_artifact(run_dir, stage="1", item_id=slot_id, content=body)
    else:
        wide_templates = list(DEMO_STAGE1_STANDARD.values())
        for idx, slot_id in enumerate(init_res["stage1_slots"]):
            base = wide_templates[idx % len(wide_templates)]
            record_artifact(
                run_dir,
                stage="1",
                item_id=slot_id,
                content=f"{base.strip()}\n\n<!-- Demo candidate slot {idx + 1} -->\n",
            )

    anon_res = anonymize_stage1(run_dir, seed=seed)

    if mode == "standard":
        for slot_id, body in DEMO_STAGE2_CRITIQUES.items():
            record_artifact(run_dir, stage="2", item_id=slot_id, content=body)
    else:
        for idx, match in enumerate(anon_res["dispatches"]):
            winner = match["label_a"] if idx % 2 == 0 else match["label_b"]
            loser = match["label_b"] if winner == match["label_a"] else match["label_a"]
            reply = (
                f"WINNER: {winner}\n"
                f"CONFIDENCE: {72 + (idx % 3) * 6}\n\n"
                f"## Decisive Reasoning\nProposal {winner} better fits single-node operational constraints.\n\n"
                f"## Fatal Flaws Exposed\nBoth {winner} and {loser} omit `journal_size_limit` and mount checks.\n\n"
                f"## Worth Preserving From Both\n[{loser}] Clean storage-interface seam for future Postgres swap.\n"
            )
            record_artifact(run_dir, stage="match", item_id=match["match_id"], content=reply)
        elo1 = elo_update_run(run_dir, round_num=1, next_round=True, seed=seed)
        for idx, match in enumerate(elo1.get("dispatches") or []):
            winner = match["label_b"] if idx % 2 == 0 else match["label_a"]
            loser = match["label_a"] if winner == match["label_b"] else match["label_b"]
            reply = (
                f"WINNER: {winner}\n"
                f"CONFIDENCE: {78 + (idx % 2) * 8}\n\n"
                f"## Decisive Reasoning\nProposal {winner} avoids speculative consensus overhead.\n\n"
                f"## Fatal Flaws Exposed\nCheck fsync latency under `synchronous=FULL` before shipping.\n\n"
                f"## Worth Preserving From Both\n[{loser}] Explicit schema migration table.\n"
            )
            record_artifact(run_dir, stage="match", item_id=match["match_id"], content=reply)
        elo_update_run(run_dir, round_num=2)

    ver_res = record_verification(run_dir, content=DEMO_VERIFICATION)
    pack_judge_prompt(run_dir)
    record_artifact(run_dir, stage="3", item_id="judge", content=DEMO_STAGE3_VERDICT)
    rev_res = reveal_run(run_dir)

    key_path = Path(run_dir) / "sealed" / "key.json"
    key_mode = oct(stat.S_IMODE(key_path.stat().st_mode))

    return {
        "ok": True,
        "demo": True,
        "mode": mode,
        "run_dir": run_dir,
        "labels": anon_res["labels"],
        "scrub_counts": anon_res["scrub_counts"],
        "sealed_key_path": str(key_path),
        "sealed_key_mode": key_mode,
        "verification_path": ver_res["verification"]["path"],
        "report_path": rev_res["report_path"],
        "attribution": rev_res["attribution"],
        "standings": rev_res["standings"],
    }
