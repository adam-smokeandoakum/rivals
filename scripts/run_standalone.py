#!/usr/bin/env python3
"""Optional stdlib-only standalone runner for driving rivals outside T3 Code.

Supports three backends:
  - mock:       Deterministic offline dry run (zero API keys, zero network).
  - cli:        Parallel subprocess calls to local agent CLIs (claude, codex, gemini).
  - openrouter: Parallel HTTPS calls to OpenRouter using OPENROUTER_API_KEY from env.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rivals_cli.roster import load_roster_config  # noqa: E402
from rivals_cli.run_state import (  # noqa: E402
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

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_CLI_COMMANDS: dict[str, list[str]] = {
    "gemini": ["gemini", "-m", "{model}"],
    "claude": ["claude", "-p", "--model", "{model}"],
    "codex": ["codex", "exec", "-m", "{model}", "-"],
}


def _mock_reply(dispatch: dict[str, Any], stage: str) -> str:
    if stage == "1":
        slot_id = dispatch["slot_id"]
        lens = dispatch.get("lens") or "default"
        return (
            f"## Proposed Architecture / Plan\n"
            f"Mock proposal for slot `{slot_id}` (lens: {lens}). Keep design minimal and testable.\n\n"
            f"## Key Decisions & Confidence\n"
            f"- Prefer reversible rollout behind a feature flag (80%).\n\n"
            f"## Top 3 Assumptions That Would Break This Plan\n"
            f"1. Workload fits single-node limits.\n"
            f"2. External API contract stays stable.\n"
            f"3. Telemetry catches regressions within 24h.\n\n"
            f"## Risks & Rejected Alternatives\n"
            f"- Rejected big-bang rewrite due to rollback risk.\n\n"
            f"## Verification / Success Criteria\n"
            f"- Integration tests pass with zero regression.\n"
        )
    if stage == "2":
        slot_id = dispatch["slot_id"]
        order = ", ".join(dispatch.get("presentation_order") or [])
        return (
            f"## Fatal Flaws & Unverified Claims (Per Proposal)\n"
            f"Mock red-team critique from `{slot_id}` over order [{order}]. Check unverified latency claims.\n\n"
            f"## Blind Spots Shared by ALL Proposals\n"
            f"- Missing rollback time objective.\n\n"
            f"## Strongest Surviving Ideas Worth Preserving\n"
            f"- Reversible feature-flag rollout.\n\n"
            f"## Strictly Simpler or Stronger Alternative (If Any)\n"
            f"None in mock mode.\n\n"
            f"## Failure-Mode Stress Matrix\n"
            f"| Risk | Status |\n|---|---|\n| Rollback | Needs test |\n"
        )
    if stage == "match":
        lbl_a = dispatch["label_a"]
        lbl_b = dispatch["label_b"]
        stable_bit = zlib.crc32(dispatch["match_id"].encode("utf-8")) % 2
        winner, loser = (lbl_a, lbl_b) if stable_bit == 0 else (lbl_b, lbl_a)
        return (
            f"WINNER: {winner}\n"
            f"CONFIDENCE: 76\n\n"
            f"## Decisive Reasoning\n"
            f"Mock judge prefers Proposal {winner} for lower operational risk.\n\n"
            f"## Fatal Flaws Exposed\n"
            f"Both Proposal {lbl_a} and Proposal {lbl_b} need measured benchmarks.\n\n"
            f"## Worth Preserving From Both\n"
            f"[{loser}] Retain rollback verification check.\n"
        )
    return (
        "## Trajectory Scorecard\n"
        "| Proposal | Trajectory Verdict |\n|---|---|\n| All | Synthesized in mock mode. |\n\n"
        "## Synthesized Winning Plan\n"
        "Adopt the minimal reversible rollout [from A] with rollback telemetry [from B].\n\n"
        "## Ideas Rejected & Why\n"
        "- Big-bang rewrite: unverified risk and poor reversibility.\n\n"
        "## Irreducible Trade-offs Requiring User Decision\n"
        "None (mock run).\n\n"
        "## Verification & Next-Step Checklist\n"
        "- [ ] Replace mock outputs with a real backend (`--backend cli` or `--backend openrouter`).\n"
    )


def _call_cli(
    dispatch: dict[str, Any],
    prompt_path: Path,
    *,
    config: dict[str, Any] | None,
    timeout: int,
) -> str:
    family = str(dispatch.get("family") or "").lower()
    provider = str(dispatch.get("providerInstanceId") or "").lower()
    model = str(dispatch.get("model") or "")
    cfg_cmds = (config or {}).get("cli_commands") if isinstance(config, dict) else None
    template: list[str] | None = None
    if isinstance(cfg_cmds, dict):
        raw_tpl = cfg_cmds.get(provider) or cfg_cmds.get(family)
        if isinstance(raw_tpl, list) and all(isinstance(x, str) for x in raw_tpl):
            template = raw_tpl
    if template is None:
        key = family if family in DEFAULT_CLI_COMMANDS else provider
        if key not in DEFAULT_CLI_COMMANDS:
            raise ValueError(
                f"No CLI command template configured for provider={provider!r} family={family!r}. "
                "Add it under `cli_commands` in your rivals config JSON."
            )
        template = DEFAULT_CLI_COMMANDS[key]

    uses_prompt_file = any("{prompt_file}" in part for part in template)
    cmd = [
        part.replace("{model}", model).replace("{prompt_file}", str(prompt_path))
        for part in template
    ]
    prompt_text = prompt_path.read_text(encoding="utf-8")
    proc = subprocess.run(
        cmd,
        input=None if uses_prompt_file else prompt_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        shell=False,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:500]
        raise RuntimeError(f"CLI backend failed ({cmd[0]}, rc={proc.returncode}): {detail}")
    out = proc.stdout.strip()
    if not out:
        raise RuntimeError(f"CLI backend returned empty output ({cmd[0]})")
    return out


def _call_openrouter(dispatch: dict[str, Any], prompt_path: Path, *, timeout: int) -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set in the environment.")
    model = str(dispatch["model"])
    prompt_text = prompt_path.read_text(encoding="utf-8")
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt_text}],
        }
    ).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": "rivals-cli",
    }
    referer = os.environ.get("RIVALS_OPENROUTER_REFERER", "").strip()
    if referer:
        headers["HTTP-Referer"] = referer
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"OpenRouter HTTP {exc.code} for model {model}: {err_body}") from exc
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenRouter returned no choices for model {model}.")
    content = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        raise RuntimeError(f"OpenRouter returned empty message content for model {model}.")
    return content


def _execute_dispatch(
    dispatch: dict[str, Any],
    stage: str,
    *,
    backend: str,
    config: dict[str, Any] | None,
    timeout: int,
) -> str:
    if backend == "mock":
        return _mock_reply(dispatch, stage)
    prompt_path = Path(dispatch["prompt_path"])
    if backend == "cli":
        return _call_cli(dispatch, prompt_path, config=config, timeout=timeout)
    if backend == "openrouter":
        return _call_openrouter(dispatch, prompt_path, timeout=timeout)
    raise ValueError(f"Unknown backend: {backend!r}")


def _run_parallel_stage(
    run_dir: str,
    dispatches: list[dict[str, Any]],
    stage: str,
    id_key: str,
    *,
    backend: str,
    config: dict[str, Any] | None,
    timeout: int,
) -> None:
    if not dispatches:
        return
    workers = max(1, min(len(dispatches), 6))
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(
                _execute_dispatch,
                dispatch,
                stage,
                backend=backend,
                config=config,
                timeout=timeout,
            ): dispatch
            for dispatch in dispatches
        }
        for fut in as_completed(future_map):
            dispatch = future_map[fut]
            item_id = dispatch[id_key]
            try:
                reply = fut.result()
                record_artifact(run_dir, stage=stage, item_id=item_id, content=reply)
            except Exception as exc:
                errors.append(f"{item_id}: {exc}")
    if errors:
        raise RuntimeError(f"Stage {stage} failed for {len(errors)} slot(s): " + "; ".join(errors))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_standalone.py",
        description="Run a complete rivals session using mock, local agent CLIs, or OpenRouter.",
    )
    parser.add_argument("topic", help="Decision, research, or planning topic.")
    parser.add_argument("--mode", choices=("standard", "fast", "wide"), default="standard")
    parser.add_argument("--domain", choices=("technical", "creative", "research"), default="technical")
    parser.add_argument("--candidates", type=int, default=6)
    parser.add_argument("--config", help="Optional rivals JSON config path.")
    parser.add_argument("--dossier", help="Optional path to a Stage-0 dossier markdown file.")
    parser.add_argument("--verify-file", help="Optional Stage 2.5 grounded verification addendum file.")
    parser.add_argument("--out-dir", help="Explicit run directory override.")
    parser.add_argument("--seed", type=int, help="Optional RNG seed for reproducible shuffling.")
    parser.add_argument("--backend", choices=("mock", "cli", "openrouter"), default="mock")
    parser.add_argument("--timeout", type=int, default=300, help="Per-call timeout in seconds.")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_roster_config(args.config)
        init_res = init_run(
            args.topic,
            mode=args.mode,
            domain=args.domain,
            candidates=args.candidates,
            out_dir=args.out_dir,
            seed=args.seed,
            config_path=args.config,
        )
        run_dir = init_res["run_dir"]

        if args.dossier:
            dossier_text = Path(args.dossier).expanduser().read_text(encoding="utf-8")
            record_dossier(run_dir, content=dossier_text)
        else:
            record_dossier(run_dir, skip=True, reason="No external dossier passed to standalone runner.")

        s1 = generate_stage1_prompts(run_dir)
        _run_parallel_stage(
            run_dir,
            s1["dispatches"],
            "1",
            "slot_id",
            backend=args.backend,
            config=config,
            timeout=args.timeout,
        )

        anon = anonymize_stage1(run_dir, seed=args.seed)
        if args.mode == "wide":
            _run_parallel_stage(
                run_dir,
                anon["dispatches"],
                "match",
                "match_id",
                backend=args.backend,
                config=config,
                timeout=args.timeout,
            )
            elo1 = elo_update_run(run_dir, round_num=1, next_round=True, seed=args.seed)
            if not elo1.get("early_stop_recommended") and elo1.get("dispatches"):
                _run_parallel_stage(
                    run_dir,
                    elo1["dispatches"],
                    "match",
                    "match_id",
                    backend=args.backend,
                    config=config,
                    timeout=args.timeout,
                )
                elo_update_run(run_dir, round_num=2, seed=args.seed)
        else:
            _run_parallel_stage(
                run_dir,
                anon["dispatches"],
                "2",
                "slot_id",
                backend=args.backend,
                config=config,
                timeout=args.timeout,
            )

        if args.verify_file:
            ver_text = Path(args.verify_file).expanduser().read_text(encoding="utf-8")
            record_verification(run_dir, content=ver_text)
        else:
            record_verification(
                run_dir,
                skip=True,
                reason="Standalone runner invoked without --verify-file.",
            )

        jp = pack_judge_prompt(run_dir)
        verdict = _execute_dispatch(
            {**jp["judge"], "prompt_path": jp["prompt_path"]},
            "3",
            backend=args.backend,
            config=config,
            timeout=args.timeout,
        )
        record_artifact(run_dir, stage="3", item_id="judge", content=verdict)
        rev = reveal_run(run_dir)

        summary = {
            "ok": True,
            "backend": args.backend,
            "mode": args.mode,
            "run_dir": run_dir,
            "report_path": rev["report_path"],
            "attribution": rev["attribution"],
            "standings": rev["standings"],
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"Standalone run complete ({args.backend}, {args.mode})")
            print(f"  Run directory: {run_dir}")
            print(f"  Final report:  {rev['report_path']}")
        return 0
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
