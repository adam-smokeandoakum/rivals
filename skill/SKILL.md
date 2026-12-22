---
name: rivals
description: Named "Team of Rivals" research and planning methodology (Stage 0 recall + isolated research star + evidence vault -> Stage 1 blind cross-family proposals -> Stage 2 anonymous anti-conformity red-team or wide Elo tournament -> Stage 2.5 bounded grounded verification loop -> Stage 3 trajectory-aware meta-judge -> Stage 4 reveal + institutional memory ledger). Invoke whenever the user asks to use or run `rivals` by name.
---

# `rivals` — Team of Rivals Methodology

Use `rivals` (ensure `bin/rivals` or the installed `rivals` entrypoint is on `PATH`) to orchestrate blind cross-family proposals, anonymous anti-conformity red-teaming, bounded grounded verification, trajectory meta-judging, and ACE-style cross-session memory.

> Outside T3 Code, use `scripts/run_standalone.py` with `examples/rivals.config.example.json` (`--backend mock`, `--backend cli`, or `--backend openrouter`), or pass `--config <path>` to `rivals init`.

## 1. Trigger & Flags

Natural-language trigger phrases: `use rivals on ...`, `run rivals --mode fast ...`, `run rivals --mode wide ...`, `/rivals ...` (note: the CLI flag is `--mode fast` / `--mode wide`, not `--fast` / `--wide`).

| Flag | Default | Purpose |
|---|---|---|
| `--mode standard\|fast\|wide` | `standard` | `standard`: 3 families (Gemini + Claude + OpenAI). `fast`: 2 families (Gemini + domain alternate). `wide`: `N` (5–10) candidates across 3 families with orthogonal framing lenses & 1v1 pairwise Elo (2 distinct opponents per candidate per round, max 2 rounds). |
| `--domain technical\|creative\|research` | `technical` | Selects alternate rival in `fast` mode and Stage-3 Judge family (`technical` → OpenAI/Codex, `creative` → Claude, `research` → Gemini). |
| `--hero` | off | Promotes Claude to the configured hero model (when `claudeAgent:fable` is GREEN) and ≤1 Codex slot to the hero model (when `codex` is GREEN and active astra `< 1`). Never uses `xhigh`. Exact model slugs and valid options are auto-resolved from `t3-usage` / `model-manifest.json` or `--config` at `rivals init`. |
| `--candidates N` | `6` | Number of Stage-1 candidates in `--mode wide` (`5..10`). |
| `--self-judge` | off | Lets the coordinator session act as Stage-3 Judge (unblinded: coordinator saw raw Stage-1 attribution) instead of dispatching a separate delegate. |

## 2. Closed-Loop Workflow

Always initialize first:

```bash
rivals init "<topic>" [--mode standard|fast|wide] [--domain technical|creative|research] [--hero] [--candidates 6] [--self-judge] --json
```

Capture `run_dir` from stdout. Run `rivals status --run "$RUN" --json` anytime to see the deterministic `next_action` pointer without exposing `sealed/key.json`.

### Stage 0 — Recall + Isolated Star Research + Deep Evidence Vault
1. **Recall prior institutional memory first:**
   ```bash
   rivals recall "<topic keywords>" --project "<repo-or-project>" --markdown
   ```
   Surface relevant past decisions, rejected alternatives, and especially any `[WARNING: INVALIDATED]` assumptions inside the dossier so dead ends are not repeated blindly.
2. **Isolated star gathering (zero cross-talk):** Fan out parallel read-only `self` subagents (using your configured research CLI/MCP, e.g., `t3-research`) / codebase reads on disjoint angles (official docs, failure modes/forums, academic benchmarks, local repo constraints). Never let searchers debate while searching.
3. **Keep `dossier.md` compact (<24k chars)** and store bulky primary docs, logs, or code slices in the **Deep Evidence Vault** for just-in-time pull:
   ```bash
   rivals dossier --run "$RUN" --file dossier.md --json
   rivals evidence-add --run "$RUN" --name api-spec.md --summary "Full endpoint contract and rate limits" --file /abs/path/to/spec.md --json
   ```
   (If no external dossier is needed, run `rivals dossier --run "$RUN" --skip --reason "..." --json`.)

### Stage 1 — Blind Cross-Family Proposals
1. Call `orchestrator_capabilities` once per thread before the first `delegate_task`.
2. Run `rivals stage1-prompts --run "$RUN" --json`.
3. Dispatch **all** entries in `dispatches[]` in parallel via `delegate_task` (`mode: "async"`, exact `providerInstanceId`, `model`, `options` from `dispatches[]`, passing the verbatim contents of `prompt_path`, zero parent history).
4. Stop polling—wait for reactive wakeups. Save each reply to a scratch file and record it:
   ```bash
   rivals record --run "$RUN" --stage 1 --id "<slot_id>" --file "<reply.md>" --json
   ```

### Stage 2 — Anonymize + 1-Round Anti-Conformity Fight (or `--mode wide` Elo)
1. Scrub metadata/self-references, Fisher-Yates shuffle labels (`A`, `B`, `C`, ...), seal `sealed/key.json` (`0600`), and generate leak-free Stage-2 prompts:
   ```bash
   rivals anonymize --run "$RUN" --json
   ```
   **NEVER read or print `sealed/key.json` before Stage 4.**
2. **`standard` / `fast`:** Dispatch fresh Stage-2 red-teamers from `dispatches[]` in parallel via `delegate_task` (each sees a rotated proposal order with an explicit anti-conformity mandate—no consensus). Record each:
   ```bash
   rivals record --run "$RUN" --stage 2 --id "<slot_id>" --file "<reply.md>" --json
   ```
3. **`wide`:** Dispatch Round-1 1v1 match judges from `dispatches[]`, record each via:
   ```bash
   rivals record --run "$RUN" --stage match --id "<match_id>" --file "<reply.md>" --json
   rivals elo-update --run "$RUN" --round 1 --next-round --json
   ```
   If `early_stop_recommended` is `false` and `dispatches` is non-empty, run Round 2 (max 2 rounds total, zero rematches), record, and run `rivals elo-update --run "$RUN" --round 2 --json`.

### Stage 2.5 — Bounded Grounded Verification Gate (Max 1 Loop)
Text-only reflection judges cannot break ties on external facts. If Stage 2 exposes disputed factual claims, benchmark numbers, API quirks, or shared blind spots:
- Run targeted **grounded probes** (`t3-research`, codebase inspection, quick test/benchmark script).
- Record authoritative ground truth (capped mechanically at **1** verification loop per run):
  ```bash
  rivals verify --run "$RUN" --file verification.md --json
  ```
- Otherwise skip explicitly:
  ```bash
  rivals verify --run "$RUN" --skip --reason "No disputed factual claims" --json
  ```

### Stage 3 — Trajectory-Aware Meta-Judge
1. Pack **both** unedited Stage-1 anonymous proposals, Stage 2.5 verification (if recorded), and Stage-2 critiques (or Elo standings + match transcripts + `WORTH_PRESERVING` notes):
   ```bash
   rivals judge-pack --run "$RUN" --json
   ```
2. If `judge.self_judge` is `false`, dispatch **one** fresh clean-room Judge via `delegate_task` using `judge` fields and verbatim `prompt_path`. (If `--self-judge`, judge directly from `prompt_path`.)
3. Record the verdict:
   ```bash
   rivals record --run "$RUN" --stage 3 --id judge --file "<verdict.md>" --json
   ```

### Stage 4 — Reveal & Persist Institutional Memory
1. Unseal attribution and generate `final_report.md`:
   ```bash
   rivals reveal --run "$RUN" --json
   ```
2. Present to the user:
   - the unblinded attribution table (`A/B/C → model`, Elo standings if `--mode wide`),
   - the Stage-3 synthesized winning plan **verbatim**,
   - irreducible trade-offs requiring user decision,
   - clickable link to `final_report.md`.
3. Persist settled decisions to the ACE-style append-and-curate memory ledger (default `~/.local/share/rivals/memory/ledger.jsonl`, or `~/.t3/rivals/memory/ledger.jsonl` when `~/.t3` exists; override with `RIVALS_MEMORY_DIR`) when the decision matters across sessions:
   ```bash
   rivals remember --run "$RUN" \
     --decision "<winning decision>" \
     --project "<repo>" \
     --tags "arch,planning" \
     --rejected "<rejected option>" \
     --assumption "<falsifiable assumption>" --json
   ```
   When reality later proves a recorded assumption true, false, or replaced, append an outcome without collapsing history:
   ```bash
   rivals outcome --id "<mem-...>" --verdict verified|invalidated|superseded --note "<what happened>" --json
   ```

## 3. Hard Guardrails
- **Blindness:** Never reveal real model names, `slot_id` mappings, or `sealed/key.json` before `rivals reveal`.
- **Quota safety:** Respect `t3-usage` postures returned by `rivals init` (when installed); never run `>1` concurrent Codex Astra delegate; never pass `reasoningEffort: "xhigh"` unless the user explicitly requested it.
- **Bounded loops:** Max 1 Stage-2 red-team round (`standard`/`fast`), max 2 pairwise Elo rounds (`wide`), max 1 Stage-2.5 verification pass.
- **No consensus collapse:** Never average proposals or use last-round majority voting.
- **Single-harness CLI fallback:** If running in standalone Claude Code or Codex terminal without `delegate_task`, clearly tell the user cross-provider delegation isn't mounted there, and either run isolated fresh subagents with orthogonal framing lenses or move to T3 Code for full 3-family rivalry.
