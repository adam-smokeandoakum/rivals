"""Argparse CLI entrypoint and doctor checks for rivals."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .demo import run_demo
from .memory import (
    append_memory,
    default_memory_dir,
    format_recall_markdown,
    recall_memories,
    record_outcome,
)
from .roster import discover_config_path
from .run_state import (
    add_evidence,
    anonymize_stage1,
    default_run_root,
    elo_update_run,
    generate_stage1_prompts,
    get_run_memory_context,
    get_status,
    init_run,
    pack_judge_prompt,
    record_artifact,
    record_dossier,
    record_verification,
    reveal_run,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_BIN = REPO_ROOT / "bin" / "rivals"
REPO_SKILL = REPO_ROOT / "skill"


def _read_input(file_path: str | None, use_stdin: bool) -> str:
    if file_path and use_stdin:
        raise ValueError("Pass either --file or --stdin, not both.")
    if file_path:
        return Path(file_path).expanduser().read_text(encoding="utf-8")
    if use_stdin:
        return sys.stdin.read()
    raise ValueError("Must pass --file <path> or --stdin.")


def run_doctor() -> dict[str, Any]:
    """Validate core CLI health and any optional harness integrations present."""
    checks: list[dict[str, Any]] = []
    home = Path.home()

    def add(name: str, ok: bool, detail: str, *, skipped: bool = False) -> None:
        entry: dict[str, Any] = {"name": name, "ok": bool(ok), "detail": detail}
        if skipped:
            entry["skipped"] = True
        checks.append(entry)

    # Required portable core checks.
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    add("python_version", sys.version_info >= (3, 10), f"Python {py_ver} (>= 3.10 required)")

    which_rivals = shutil.which("rivals")
    repo_exec = REPO_BIN.exists() and os.access(REPO_BIN, os.X_OK)
    add(
        "cli_executable",
        repo_exec or bool(which_rivals),
        str(REPO_BIN) if repo_exec else (which_rivals or str(REPO_BIN)),
    )

    try:
        cfg_path = discover_config_path()
    except Exception as exc:
        add("config_file", False, str(exc))
    else:
        if cfg_path is not None:
            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                add("config_file", isinstance(cfg_data, dict), str(cfg_path))
            except Exception as exc:
                add("config_file", False, f"{cfg_path}: {exc}")
        else:
            add("config_file", True, "none configured (using defaults or --config)", skipped=True)

    run_root = default_run_root()
    try:
        run_root.mkdir(parents=True, exist_ok=True)
        probe = run_root / ".doctor_write_probe"
        probe.write_text("ok\n", encoding="utf-8")
        probe.unlink()
        scratch_ok = True
        scratch_detail = str(run_root)
    except Exception as exc:
        scratch_ok = False
        scratch_detail = f"{run_root}: {exc}"
    add("scratch_dir_writable", scratch_ok, scratch_detail)

    mem_dir = default_memory_dir()
    try:
        mem_dir.mkdir(parents=True, exist_ok=True)
        mem_probe = mem_dir / ".doctor_write_probe"
        mem_probe.write_text("ok\n", encoding="utf-8")
        mem_probe.unlink()
        mem_ok = True
        mem_detail = str(mem_dir)
    except Exception as exc:
        mem_ok = False
        mem_detail = f"{mem_dir}: {exc}"
    add("memory_dir_writable", mem_ok, mem_detail)

    # Optional local harness checks (verified when installed; skipped cleanly otherwise).
    bin_symlink = home / ".local" / "bin" / "rivals"
    if bin_symlink.is_symlink() or bin_symlink.exists():
        symlink_ok = (
            bin_symlink.is_symlink()
            and bin_symlink.resolve() == REPO_BIN.resolve()
            and os.access(bin_symlink, os.X_OK)
        )
        add("cli_symlink", symlink_ok, str(bin_symlink))
    else:
        add("cli_symlink", True, f"not installed ({bin_symlink})", skipped=True)

    for opt_name in ("t3-usage", "t3-research"):
        found = shutil.which(opt_name)
        fallback = home / ".local" / "bin" / opt_name
        check_name = opt_name.replace("-", "_") + "_bin"
        if found:
            add(check_name, os.access(found, os.X_OK), found)
        elif fallback.exists() or fallback.is_symlink():
            add(check_name, fallback.exists() and os.access(fallback, os.X_OK), str(fallback))
        else:
            add(check_name, True, f"optional {opt_name} not installed", skipped=True)

    skill_symlinks = [
        home / ".gemini" / "config" / "skills" / "rivals",
        home / ".claude" / "skills" / "rivals",
        home / ".codex" / "skills" / "rivals",
    ]
    for link in skill_symlinks:
        label = f"skill:{link.parent.parent.name}"
        if link.is_symlink() or link.exists():
            valid = (
                link.is_symlink()
                and link.resolve() == REPO_SKILL.resolve()
                and (link / "SKILL.md").exists()
            )
            add(label, valid, str(link))
        else:
            add(label, True, f"optional skill link not installed ({link})", skipped=True)

    claude_cmd = home / ".claude" / "commands" / "rivals.md"
    if claude_cmd.exists() or claude_cmd.is_symlink():
        try:
            ok = "rivals" in claude_cmd.read_text(encoding="utf-8").lower()
            add("claude_command", ok, str(claude_cmd))
        except Exception as exc:
            add("claude_command", False, f"{claude_cmd}: {exc}")
    else:
        add("claude_command", True, f"optional command not installed ({claude_cmd})", skipped=True)

    agy_plugin_dir = home / ".gemini" / "config" / "plugins" / "rivals"
    plugin_installed = agy_plugin_dir.exists() or agy_plugin_dir.is_symlink()
    if plugin_installed:
        plugin_ok = (agy_plugin_dir / "plugin.json").exists() and (
            agy_plugin_dir / "rules" / "AGENTS.md"
        ).exists()
        add("agy_plugin_files", plugin_ok, str(agy_plugin_dir))

        config_candidates = [home / ".gemini" / "config" / "config.json"]
        t3_agy_root = home / ".t3" / "userdata" / "providers" / "antigravity"
        if t3_agy_root.exists():
            config_candidates.extend(sorted(t3_agy_root.glob("*/config/config.json")))
        for idx, cfg_file in enumerate(config_candidates, start=1):
            if not cfg_file.exists():
                continue
            try:
                data = json.loads(cfg_file.read_text(encoding="utf-8"))
                enabled = bool((data.get("plugins") or {}).get("rivals", {}).get("enabled") is True)
                add(f"agy_config_{idx}", enabled, str(cfg_file))
            except Exception as exc:
                add(f"agy_config_{idx}", False, f"{cfg_file}: {exc}")
    else:
        add("agy_plugin_files", True, "optional plugin not installed", skipped=True)

    instruction_files = [
        home / ".claude" / "CLAUDE.md",
        home / ".codex" / "AGENTS.md",
    ]
    for inst_path in instruction_files:
        label = f"trigger:{inst_path.name}"
        if not inst_path.exists():
            add(label, True, f"optional file absent ({inst_path})", skipped=True)
            continue
        try:
            text = inst_path.read_text(encoding="utf-8")
            if "rivals" not in text.lower():
                add(label, True, f"no rivals trigger configured ({inst_path})", skipped=True)
            else:
                ok = "rivals/skill/SKILL.md" in text
                add(label, ok, str(inst_path))
        except Exception as exc:
            add(label, False, f"{inst_path}: {exc}")

    all_ok = all(item["ok"] for item in checks)
    return {"ok": all_ok, "version": __version__, "checks": checks}


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    if "checks" in payload:
        for c in payload["checks"]:
            mark = "SKIP" if c.get("skipped") else ("PASS" if c["ok"] else "FAIL")
            print(f"[{mark}] {c['name']}: {c['detail']}")
        print(f"Doctor: {'OK' if payload['ok'] else 'FAILED'}")
        return
    if payload.get("demo"):
        print(f"Demo complete ({payload['mode']} mode)")
        print(f"  Run directory:      {payload['run_dir']}")
        print(f"  Blinded labels:     {', '.join(payload['labels'])}")
        print(f"  Identity scrubs:    {json.dumps(payload['scrub_counts'])}")
        print(f"  Sealed key (mode):  {payload['sealed_key_path']} ({payload['sealed_key_mode']})")
        print(f"  Stage 2.5 probe:    {payload['verification_path']}")
        print(f"  Final report:       {payload['report_path']}")
        return
    print(json.dumps(payload, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rivals",
        description="Team of Rivals: blind cross-family research and adversarial planning.",
    )
    parser.add_argument("--version", action="version", version=f"rivals {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize a new rivals session directory.")
    p_init.add_argument("topic", help="Decision, research, or planning topic.")
    p_init.add_argument("--mode", choices=("standard", "fast", "wide"), default="standard")
    p_init.add_argument("--domain", choices=("technical", "creative", "research"), default="technical")
    p_init.add_argument("--hero", action="store_true", help="Promote Claude to Fable and <=1 Codex slot to Astra when GREEN.")
    p_init.add_argument("--self-judge", action="store_true", help="Let coordinator act as Stage-3 Judge.")
    p_init.add_argument("--judge", choices=("auto", "gemini", "claude", "codex"), default="auto", help="Override Stage-3 Judge family.")
    p_init.add_argument("--candidates", type=int, default=6, help="Candidate count for --mode wide (5-10).")
    p_init.add_argument("--out-dir", help="Explicit run directory override.")
    p_init.add_argument("--seed", type=int, help="Optional RNG seed for reproducible shuffling.")
    p_init.add_argument("--config", help="Optional path to a standalone roster config JSON file.")
    p_init.add_argument("--usage-json", help="Optional path to a t3-usage JSON snapshot file.")
    p_init.add_argument("--json", action="store_true")

    p_demo = sub.add_parser("demo", help="Run a complete zero-API demo walkthrough.")
    p_demo.add_argument("--mode", choices=("standard", "wide"), default="standard")
    p_demo.add_argument("--out-dir", help="Explicit run directory override.")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--json", action="store_true")

    p_dos = sub.add_parser("dossier", help="Save Stage-0 evidence dossier or mark skipped.")
    p_dos.add_argument("--run", required=True)
    p_dos.add_argument("--file")
    p_dos.add_argument("--stdin", action="store_true")
    p_dos.add_argument("--skip", action="store_true")
    p_dos.add_argument("--reason")
    p_dos.add_argument("--json", action="store_true")

    p_ev = sub.add_parser("evidence-add", help="Store a bulky primary file in the run's deep evidence vault.")
    p_ev.add_argument("--run", required=True)
    p_ev.add_argument("--name", required=True, help="Short filename stored under evidence/.")
    p_ev.add_argument("--summary", required=True, help="One-line index summary.")
    p_ev.add_argument("--file")
    p_ev.add_argument("--stdin", action="store_true")
    p_ev.add_argument("--json", action="store_true")

    p_ver = sub.add_parser("verify", help="Record Stage 2.5 grounded verification addendum (bounded max 1 loop).")
    p_ver.add_argument("--run", required=True)
    p_ver.add_argument("--file")
    p_ver.add_argument("--stdin", action="store_true")
    p_ver.add_argument("--skip", action="store_true")
    p_ver.add_argument("--reason")
    p_ver.add_argument("--json", action="store_true")

    p_s1 = sub.add_parser("stage1-prompts", help="Generate Stage-1 blind proposal prompts.")
    p_s1.add_argument("--run", required=True)
    p_s1.add_argument("--json", action="store_true")

    p_rec = sub.add_parser("record", help="Record a Stage 1, 2, match, or 3 artifact.")
    p_rec.add_argument("--run", required=True)
    p_rec.add_argument("--stage", required=True, choices=("1", "2", "match", "3"))
    p_rec.add_argument("--id", required=True, dest="item_id")
    p_rec.add_argument("--file")
    p_rec.add_argument("--stdin", action="store_true")
    p_rec.add_argument("--json", action="store_true")

    p_anon = sub.add_parser("anonymize", help="Scrub, shuffle, seal key (0600), and build Stage-2/Round-1 prompts.")
    p_anon.add_argument("--run", required=True)
    p_anon.add_argument("--seed", type=int)
    p_anon.add_argument("--allow-partial", action="store_true")
    p_anon.add_argument("--force", action="store_true", help="Reset existing Stage 2/match artifacts and re-anonymize.")
    p_anon.add_argument("--json", action="store_true")

    p_elo = sub.add_parser("elo-update", help="Compute Elo standings for --mode wide runs.")
    p_elo.add_argument("--run", required=True)
    p_elo.add_argument("--round", type=int, default=1, dest="round_num")
    p_elo.add_argument("--next-round", action="store_true")
    p_elo.add_argument("--seed", type=int)
    p_elo.add_argument("--json", action="store_true")

    p_judge = sub.add_parser("judge-pack", help="Pack Stage-1 + Stage-2 trajectory prompt for Stage-3 Judge.")
    p_judge.add_argument("--run", required=True)
    p_judge.add_argument("--allow-partial", action="store_true")
    p_judge.add_argument("--json", action="store_true")

    p_rev = sub.add_parser("reveal", help="Unblind attribution key and write final_report.md.")
    p_rev.add_argument("--run", required=True)
    p_rev.add_argument("--json", action="store_true")

    p_stat = sub.add_parser("status", help="Inspect current run status.")
    p_stat.add_argument("--run", required=True)
    p_stat.add_argument("--json", action="store_true")

    p_rem = sub.add_parser("remember", help="Persist a settled rivals decision to the ACE-style memory ledger.")
    p_rem.add_argument("--run", required=True)
    p_rem.add_argument("--decision", required=True)
    p_rem.add_argument("--project")
    p_rem.add_argument("--tags", help="Comma-separated tags.")
    p_rem.add_argument("--rejected", action="append", default=[], help="Rejected alternative (repeatable).")
    p_rem.add_argument("--assumption", action="append", default=[], help="Falsifiable assumption (repeatable).")
    p_rem.add_argument("--memory-dir")
    p_rem.add_argument("--json", action="store_true")

    p_rec_mem = sub.add_parser("recall", help="Search prior institutional decisions & invalidated assumptions.")
    p_rec_mem.add_argument("query")
    p_rec_mem.add_argument("--project")
    p_rec_mem.add_argument("--tags", help="Comma-separated tags.")
    p_rec_mem.add_argument("--limit", type=int, default=5)
    p_rec_mem.add_argument("--markdown", action="store_true")
    p_rec_mem.add_argument("--memory-dir")
    p_rec_mem.add_argument("--json", action="store_true")

    p_out = sub.add_parser("outcome", help="Update a memory record with verified|invalidated|superseded outcome.")
    p_out.add_argument("--id", required=True, dest="memory_id")
    p_out.add_argument("--verdict", required=True, choices=("verified", "invalidated", "superseded"))
    p_out.add_argument("--note", required=True)
    p_out.add_argument("--memory-dir")
    p_out.add_argument("--json", action="store_true")

    p_doc = sub.add_parser("doctor", help="Validate core CLI health and optional local harness integrations.")
    p_doc.add_argument("--json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "json", False))

    try:
        if args.command == "init":
            payload = init_run(
                args.topic,
                mode=args.mode,
                domain=args.domain,
                hero=args.hero,
                self_judge=args.self_judge,
                candidates=args.candidates,
                out_dir=args.out_dir,
                seed=args.seed,
                usage_json_path=args.usage_json,
                judge_family=None if args.judge == "auto" else args.judge,
                config_path=args.config,
            )
        elif args.command == "demo":
            payload = run_demo(
                mode=args.mode,
                out_dir=args.out_dir,
                seed=args.seed,
            )
        elif args.command == "dossier":
            content = None if args.skip else _read_input(args.file, args.stdin)
            payload = record_dossier(args.run, content=content, skip=args.skip, reason=args.reason)
        elif args.command == "evidence-add":
            content = _read_input(args.file, args.stdin)
            payload = add_evidence(args.run, name=args.name, summary=args.summary, content=content)
        elif args.command == "verify":
            content = None if args.skip else _read_input(args.file, args.stdin)
            payload = record_verification(args.run, content=content, skip=args.skip, reason=args.reason)
        elif args.command == "stage1-prompts":
            payload = generate_stage1_prompts(args.run)
        elif args.command == "record":
            content = _read_input(args.file, args.stdin)
            payload = record_artifact(args.run, stage=args.stage, item_id=args.item_id, content=content)
        elif args.command == "anonymize":
            payload = anonymize_stage1(args.run, seed=args.seed, allow_partial=args.allow_partial, force=args.force)
        elif args.command == "elo-update":
            payload = elo_update_run(
                args.run,
                round_num=args.round_num,
                next_round=args.next_round,
                seed=args.seed,
            )
        elif args.command == "judge-pack":
            payload = pack_judge_prompt(args.run, allow_partial=args.allow_partial)
        elif args.command == "reveal":
            payload = reveal_run(args.run)
        elif args.command == "status":
            payload = get_status(args.run)
        elif args.command == "remember":
            ctx = get_run_memory_context(args.run)
            tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
            record = append_memory(
                topic=ctx["topic"],
                decision=args.decision,
                project=args.project,
                domain=ctx["domain"],
                tags=tags,
                rejected=args.rejected,
                assumptions=args.assumption,
                run_dir=ctx["run_dir"],
                models_used=ctx["models_used"],
                memory_dir=args.memory_dir,
            )
            payload = {"ok": True, "record": record}
        elif args.command == "recall":
            tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
            records = recall_memories(
                args.query,
                project=args.project,
                tags=tags,
                limit=args.limit,
                memory_dir=args.memory_dir,
            )
            if args.markdown and not as_json:
                print(format_recall_markdown(records), end="")
                return 0
            payload = {
                "ok": True,
                "count": len(records),
                "records": records,
                "markdown": format_recall_markdown(records),
            }
        elif args.command == "outcome":
            updated = record_outcome(
                args.memory_id,
                args.verdict,
                args.note,
                memory_dir=args.memory_dir,
            )
            payload = {"ok": True, "record": updated}
        elif args.command == "doctor":
            payload = run_doctor()
            _emit(payload, as_json)
            return 0 if payload["ok"] else 1
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except Exception as exc:
        err_payload = {"ok": False, "error": str(exc)}
        if as_json:
            print(json.dumps(err_payload, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    _emit(payload, as_json)
    return 0
