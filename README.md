# `rivals`

`rivals` is a small Python CLI (standard library only, macOS/Linux) that structures a multi-model review: independent proposals, one round of anonymous critique, an optional fact-check step, then a judge. Each stage is motivated by a published failure mode of multi-agent debate. **It has not been benchmarked against a single-prompt baseline.**

The `rivals` command never calls a model. It manages prompts, label anonymization, state, pairwise Elo scheduling, reports, and an append-only decision ledger. Models are called either by your coding agent (through `skill/`) or by `scripts/run_standalone.py`.

---

## How It Runs

| Route | Who calls the models | Cross-family? | Stage 2.5 verification |
|---|---|---|---|
| T3 Code + `skill/` | Coordinator agent via multi-provider delegation | Yes (3 families) | Live tool/codebase checks by the coordinator |
| Claude Code or Codex alone + `skill/` | Same-harness subagents with distinct lenses | No (same harness only) | Live tool/codebase checks by the coordinator |
| `scripts/run_standalone.py` | OpenRouter API or local CLIs (`claude`, `codex`, `gemini`) | Yes (3 configured models) | Skipped unless you pass a prepared `--verify-file` |
| `rivals demo` | Canned fixtures (no API calls) | Simulated | Canned probe fixture (proves plumbing, not quality) |

### Modes and Call Counts

| Mode | Stage 1 | Stage 2 | Stage 3 | Total LLM calls (excl. Stage 0 & 2.5) |
|---|---:|---:|---:|---:|
| `fast` | 2 proposals | 2 critiques | 1 judge | **5** |
| `standard` (default) | 3 proposals | 3 critiques | 1 judge | **7** |
| `wide` (`--candidates 6`, experimental) | 6 proposals | 12 pairwise matches (2 rounds × 6) | 1 judge | **19** |

We have not recorded token or dollar totals across historical runs; expect cost and latency to scale roughly with call count and context size (Stage 3 reads all Stage-1 proposals and Stage-2 outputs together).

---

## 60-Second Quickstart

Requires Python >= 3.10 on macOS or Linux (uses POSIX `fcntl.flock`; no Windows lock fallback). No third-party Python packages are required, though live runs require API or CLI access to models.

```bash
git clone https://github.com/adam-smokeandoakum/rivals.git
cd rivals
```

### 1. Inspect the plumbing with zero API keys

```bash
./bin/rivals demo
# or inspect the 6-candidate pairwise Elo workflow:
./bin/rivals demo --mode wide
```

Both commands use canned fixtures to exercise blinding, identity scrubbing, `0600` key sealing, Stage 2.5 packing, Elo scheduling, and report generation — they prove the plumbing works, not output quality.

### 2. Run standalone (mock, OpenRouter, or local CLIs)

Copy [`examples/rivals.config.example.json`](examples/rivals.config.example.json) to `./rivals.json` or `~/.config/rivals/config.json` and update the model slugs to match active models on your provider:

```bash
# Offline deterministic dry run (canned replies, zero network)
python3 scripts/run_standalone.py --backend mock "Compare queue architectures"

# OpenRouter (reads OPENROUTER_API_KEY from env; never written to disk)
export OPENROUTER_API_KEY="sk-or-..."
python3 scripts/run_standalone.py --backend openrouter --config ./rivals.json \
  "Design webhook retry semantics for multi-tenant delivery"

# If you already have a shared dossier or prepared verification notes:
python3 scripts/run_standalone.py --backend openrouter --config ./rivals.json \
  --dossier dossier.md --verify-file verification.md \
  "Design webhook retry semantics for multi-tenant delivery"

# Local agent CLIs (configured under `cli_commands` in rivals.json)
python3 scripts/run_standalone.py --backend cli --config ./rivals.json \
  "Audit migration rollback strategy"
```

Note on `scripts/run_standalone.py`: it is a lightweight batch runner. Stage 2.5 is recorded as `skipped` unless you supply `--verify-file`, and any failed model call stops the run (no automatic retry or resume). For interactive Stage 2.5 fact-checking between Stage 2 and Stage 3, drive the CLI via an agent skill or run the stage commands step by step.

### 3. Install the CLI and optional agent skill

```bash
pip install -e .        # installs `rivals` on PATH (does not install scripts/run_standalone.py)
rivals doctor           # verifies core health and any detected local integrations
python3 -m unittest discover -s tests
```

To use the coordinator protocol in Claude Code or Codex (same-harness lens mode unless your host mounts cross-provider delegation; see [`skill/SKILL.md`](skill/SKILL.md)):

```bash
mkdir -p ~/.claude/skills && ln -s "$PWD/skill" ~/.claude/skills/rivals
mkdir -p ~/.codex/skills  && ln -s "$PWD/skill" ~/.codex/skills/rivals
```

* Default run storage: `$RIVALS_RUN_DIR`, else `$XDG_STATE_HOME/rivals/runs` (`~/.local/state/rivals/runs`).
* Default memory ledger: `$RIVALS_MEMORY_DIR`, else `$XDG_DATA_HOME/rivals/memory` (`~/.local/share/rivals/memory`).
* Optional T3 integration: when `~/.t3` exists, storage defaults to `~/.t3/scratch/rivals` and `~/.t3/rivals/memory`. If `t3-usage` is on `PATH`, `rivals init` reads live quota postures automatically; without a config file or `t3-usage`, `init` defaults to `YELLOW` (conservative: lower reasoning effort, top-tier hero models disabled).

---

## Why Multi-Agent Skeptics Are Mostly Right

Published results on multi-agent debate are mixed. One evaluation of five methods across nine benchmarks found they often fail to beat simple single-agent baselines despite using more compute ([arXiv:2502.08788](https://arxiv.org/abs/2502.08788)). The papers below motivated `rivals`'s design; they do not validate it.

| Published finding | What `rivals` does | What remains unproven / cuts against it |
|---|---|---|
| Majority voting accounts for most gains attributed to debate; inter-agent debate alone induces a martingale over beliefs ([arXiv:2508.17536](https://arxiv.org/abs/2508.17536)). Model heterogeneity consistently improved debate frameworks ([arXiv:2502.08788](https://arxiv.org/abs/2502.08788)). | Keeps independent drafts across three vendor families (Google, Anthropic, OpenAI) and skips multi-round debate. Open-ended plans have no closed answer set to vote on. | Whether cross-family synthesis beats one strong prompt on real engineering tasks. |
| A repeated wrong answer with no speaker caused harmful revision in 66.5% of initially correct cases vs. 10.3% on a plain re-ask ([arXiv:2607.05545](https://arxiv.org/abs/2607.05545)). Debate raised unanimous wrong answers by 3.1–7.4 pp relative to reflection, with small estimated accuracy gains over initial voting ([arXiv:2610.35930](https://arxiv.org/abs/2610.35930)). | Caps critique at one round with zero revision-to-consensus loop, borrowing anti-conformity prompting from [FREE-MAD](https://aclanthology.org/2026.findings-acl.1600/). | FREE-MAD uses a score-based decision rule; `rivals` uses an LLM judge. Skipping revision also trades away corrections: in [arXiv:2609.35279](https://arxiv.org/abs/2609.35279), freezing homogeneous debate prevented 251 collapses but lost 804 corrections. |
| Competitive debate can reduce to cheap talk, and consensus-seeking debate can filter out useful disagreement ([arXiv:2510.20963](https://arxiv.org/abs/2510.20963)). | Generates Stage-1 proposals in isolation and uses Stage-2 disagreements to target external checks in Stage 2.5. | That paper's remedy is a collaborative protocol, which `rivals` does not implement; Stage 2.5 is our own mitigation, and `--mode wide` Elo matches remain vulnerable to persuasive prose without grounding. |
| Eight LLM reviewers scored papers only as well as 2.4–3.0 humans, with scoring errors 2–4× as correlated ([arXiv:2612.05742](https://arxiv.org/abs/2612.05742)). | Caps default panels at three families (cost choice, not an independence plateau), injects orthogonal lenses if fallbacks collapse slots onto one family, and relies on Stage 2.5 + human sign-off. | The paper tested six remedies, including diversifying models and discouraging conformity; none restored independent judgment while improving panel scoring. |
| Authors of 44 economics meta-analyses preferred a single pass over two debate tools (one spending ~30× tokens). An out-of-family AI judge would have reversed that preference ([arXiv:2607.14713](https://arxiv.org/abs/2607.14713)). | Feeds the judge unedited Stage-1 originals + Stage 2.5 checks + Stage 2 critiques, requires an explicit "Irreducible Trade-offs Requiring User Decision" section, and tracks real outcomes via `rivals outcome`. | This is the closest published test of tools like `rivals`, and the debate tools lost. The default Stage-3 judge is still an LLM. |

---

## Two Case Studies (`n = 2`, No Baseline)

These are qualitative, self-reported runs from December 2026 (no single-prompt baseline was run; a single strong reviewer with tool access might have caught some of the same defects). Raw run directories are not committed here; `rivals demo` generates the same report structure locally.

### Case Study 1 — `rivals` Auditing Itself (`standard` mode, `technical`)

Three blinded Stage-1 proposals (unblinded: A = Anthropic Claude Opus, B = OpenAI GPT, C = Google Gemini) critiqued each other anonymously, ran Stage 2.5 codebase probes, and were judged by OpenAI GPT (same-family overlap with B, flagged in the report provenance).

* Code defects caught and fixed: missing usage snapshots silently defaulting to `GREEN`; permissive `WINNER:` regex letting quoted text hijack Elo verdicts; quota fallbacks collapsing two slots onto one family without assigning distinct lenses; unlocked manifest/ledger writes risking lost updates or crashing recall on corrupt JSONL; and over-claiming strong blindness from a `0600` file under one OS user.
* Stage 2.5 checks (both directions): Proposal C claimed a `33.6` bound for Round-1 Elo gain. An exhaustive 5-entry replay produced `+39.6190` — the largest rating gain above `1500.0` any entry could reach in Round 1 of a 5-entry bracket — refuting C's `33.6` calculation while confirming the legacy `>40` Round-1 early-stop rule could never fire (retired). Stage 2.5 also refuted a false Stage-2 claim that `standard` mode lacked cyclic reviewer rotation.
* Scope rejected as bloat: a third Swiss round (5 entries exhaust all pairs in 2 rounds; 6 entries gain only 1 opponent), confidence-driven Elo early stopping, blanket full-text model-name stripping, and a default 4-call judge panel before benchmarking against a single-pass baseline.

### Case Study 2 — Air-Gapped Open-Weight Archival Plan (`standard` mode, `research`)

Question: design a lawful, single-drive-copy offline archive of open-weight models and inference tooling. No Stage-1 proposal survived intact:

* Proposal A overflowed its own 24 TB cold drive (25.7 TB + 5% parity ≈ 27 TB).
* Proposal B capped at 3.5–4.7 TB on bare 8 TB consumer drives (SMR risk, no parity/ECC) and omitted large frontier checkpoints.
* Proposal C assumed uploading 2.1–3.5 TB over residential upstream inside a 3–4 hour cloud rental and blocked outbound networking after model load instead of before.
* Stage 2.5 reversals: live checks confirmed mirror coverage (~8.6–10.3 TB offloaded), caught an org-namespace mismatch, flagged an HTTP 401 unpublished checkpoint, and exposed API storage totals inflated 2.0×–6.9× over active `main` checkout bytes.
* Synthesized outcome: right-sized to 18.58 TB + 10% `par2` = 20.44 TB on one 24 TB recertified CMR drive per cold copy, with pre-load network blocking.

---

## When NOT to Use `rivals`

A single frontier model is faster, cheaper, and better for most work. Skip `rivals` when:

* You have an instant deterministic verifier (unit tests, compiler, typechecker, linter) — run the verifier instead of three opinions.
* The task is routine coding or well-specified refactoring.
* You want polished prose in one voice, or fixed-length feedback on finished research manuscripts ([arXiv:2607.14713](https://arxiv.org/abs/2607.14713)).
* The decision is cheap and reversible.

Use `rivals` as an opt-in escalation when one unchallenged premise carries asymmetric tail risk: architecture design, irreversible migrations, licensing or security reviews, or high-stakes research plans.

---

## Architecture and 6 Reusable Primitives

The core split: keep blinding, shuffling, locking, Elo scheduling, and ledger persistence in deterministic stdlib Python; let LLMs only propose, critique, and synthesize.

```text
Stage 0   recall memory ledger + isolated research -> compact dossier.md + evidence/ vault
Stage 1   blind cross-family proposals (parallel, zero peer cross-talk)
Stage 2   scrub identity -> shuffle labels -> seal key (0600) -> 1-round anti-conformity red-team
          (or --mode wide: 5-10 orthogonal-lens candidates + max 2 rounds of 1v1 Elo)
Stage 2.5 bounded grounded verification (max 1 loop) -> check disputed claims against real sources
Stage 3   trajectory-aware meta-judge over unedited Stage 1 + Stage 2.5 + Stage 2 (no majority vote)
Stage 4   reveal attribution table -> final_report.md -> persist decision/assumptions to ledger.jsonl
```

Individual modules can be copied independently:

1. Selective Identity Scrubber — [`rivals_cli/anonymizer.py`](rivals_cli/anonymizer.py): strips metadata headers, sign-offs, slot IDs, and `"As <Model>..."` self-references while preserving neutral technical comparisons (e.g., `"Comparing Claude vs Gemini vs GPT latency"`), and rotates proposal order per reviewer.
2. Pairwise Elo Scheduler and Parser — [`rivals_cli/tournament.py`](rivals_cli/tournament.py): pairs two distinct opponents per candidate per round (at most two rounds, zero rematches), uses confidence-scaled Elo K in `[16, 32]`, extracts `WORTH_PRESERVING` notes from losing proposals, and anchors `WINNER:` parsing to a trailing fenced JSON block or the first 10 non-empty lines so quoted text cannot hijack verdicts.
3. Bounded Verification Gate and Locked State Machine — [`rivals_cli/run_state.py`](rivals_cli/run_state.py): enforces `loops <= 1` on Stage 2.5, refuses re-anonymization once Stage 2 artifacts exist without `--force`, uses `fcntl.flock` + atomic temp-file replacement, and indexes bulky `evidence/` files outside prompts for on-demand reads.
4. Trajectory-Aware Prompt Pack — [`rivals_cli/prompts.py`](rivals_cli/prompts.py): gives the judge unedited Stage-1 originals, Stage 2.5 verification notes (if recorded), and Stage-2 critiques under an untrusted-data boundary, explicitly forbidding majority voting or consensus averaging.
5. Invalidated-Boosted Memory Ledger — [`rivals_cli/memory.py`](rivals_cli/memory.py): append-and-curate `ledger.jsonl` storing decisions, rejected alternatives, and falsifiable assumptions. When reality later disproves an assumption (`rivals outcome --verdict invalidated`), future `rivals recall` boosts it and marks it `[WARNING: INVALIDATED]`.
6. Fallback Auto-Lens Injection — [`rivals_cli/roster.py`](rivals_cli/roster.py): loads standalone JSON config or optional `t3-usage` postures; if quota fallbacks collapse two or more Stage-1 slots onto the same realized model family, distinct orthogonal framing lenses are injected automatically.

---

## CLI Reference (16 Commands)

### Start here
```bash
rivals demo [--mode standard|wide] [--out-dir path] [--seed int] --json
rivals doctor [--json]
rivals status --run <dir> --json
```

### Run stages
```bash
rivals init "<topic>" [--mode standard|fast|wide] [--domain technical|creative|research] [--hero] [--candidates 6] [--judge auto|gemini|claude|codex] [--self-judge] [--config path] [--usage-json path] [--seed int] --json
rivals dossier --run <dir> (--file path | --stdin | --skip --reason text) --json
rivals evidence-add --run <dir> --name file.md --summary text (--file path | --stdin) --json
rivals stage1-prompts --run <dir> --json
rivals record --run <dir> --stage <1|2|match|3> --id <slot|match|judge> (--file path | --stdin) --json
rivals anonymize --run <dir> [--seed int] [--allow-partial] [--force] --json
rivals elo-update --run <dir> [--round 1] [--next-round] [--seed int] --json
rivals verify --run <dir> (--file path | --stdin | --skip --reason text) --json
rivals judge-pack --run <dir> [--allow-partial] --json
rivals reveal --run <dir> --json
```

* `--mode fast`: 2 families (Google + domain alternate) instead of 3 (5 calls total).
* `--hero`: opts into higher-tier configured hero slots (capped at <=1 concurrent top-tier Codex slot when `t3-usage` is active).
* `--self-judge`: the coordinating agent acts as Stage-3 Judge, having already seen raw Stage-1 attribution. This is unblinded and flagged as such in `final_report.md`.

### Memory ledger
```bash
rivals recall "<query>" [--project name] [--tags a,b] [--limit 5] [--markdown] [--memory-dir path]
rivals remember --run <dir> --decision text [--project name] [--tags a,b] [--rejected ...] [--assumption ...] [--memory-dir path] --json
rivals outcome --id <mem-id> --verdict <verified|invalidated|superseded> --note text [--memory-dir path] --json
```

---

## Security and Data

Prompts, dossiers, and indexed evidence files are sent to whichever external model providers you configure — do not include secrets, customer PII, or code outside your approved provider boundary. In `scripts/run_standalone.py`, the `--backend cli` mode executes command templates from your JSON config file; treat that config file as executable code. Run directories and `ledger.jsonl` are stored as plaintext on disk. Fetched web pages and model outputs can carry prompt injection; run tool-using agents with restricted permissions during Stage 0 and Stage 2.5.

---

## Known Limits

* Label-anonymous is not sandbox-isolated blindness. Setting `0600` on `sealed/key.json` prevents prompt templates from leaking author names, and prompt guardrails tell agents not to inspect sibling folders — but same-user OS processes share filesystem access unless your launcher enforces container/sandbox isolation. In addition, label scrubbing cannot hide stylistic fingerprints, and models can sometimes recognize their own prose. `final_report.md` labels runs as `label-anonymous`.
* Same-family judge overlap in `standard` mode. Default judges are OpenAI (`technical`), Anthropic (`creative`), and Google (`research`), and `--judge` selects among those same three families — so in 3-family `standard` mode the judge's family also competed in Stage 1. `final_report.md` discloses this overlap explicitly.
* Correlated LLM blind spots persist. Per [arXiv:2612.05742](https://arxiv.org/abs/2612.05742), eight LLM reviewers scored papers only as well as 2.4–3.0 humans, and none of the paper's six prompting/diversification remedies restored independent judgment while improving scoring. Stage 2.5 external checks (which can themselves be wrong) and human review of irreducible trade-offs carry the load that adding models cannot.
* No single-prompt benchmark. Do not validate `rivals` using LLM-as-a-judge win rates. Keep `--mode wide` experimental until tested against a single-pass baseline on your own tasks.
* Manual, lexical memory. `rivals recall` uses keyword overlap plus project/tag boosts (no embeddings), and `rivals outcome` must be recorded manually after reality tests your assumptions.

## License

MIT — see [`LICENSE`](LICENSE).
