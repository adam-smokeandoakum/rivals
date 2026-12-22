"""Unit and end-to-end tests for the rivals CLI, roster, anonymizer, tournament, and memory."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rivals_cli import anonymizer, memory, roster, tournament  # noqa: E402

CLI = str(REPO_ROOT / "bin" / "rivals")


def _snap(
    *,
    gemini: str = "GREEN",
    partner: str = "GREEN",
    core: str = "GREEN",
    fable: str = "GREEN",
    codex: str = "GREEN",
    active_astra: int = 0,
) -> dict:
    return {
        "pools": {
            "antigravity:gemini": {"posture": gemini},
            "antigravity:partner_claude": {"posture": partner},
            "claudeAgent:core": {"posture": core},
            "claudeAgent:fable": {"posture": fable},
            "codex": {"posture": codex},
        },
        "runtime": {
            "by_provider_model": {
                "codex:gpt-6.3-astra": active_astra,
            }
        },
    }


def _run_cli(*args: str, env: dict | None = None) -> tuple[int, dict]:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        [CLI, *args, "--json"],
        capture_output=True,
        text=True,
        env=merged_env,
        check=False,
    )
    payload = json.loads(proc.stdout)
    return proc.returncode, payload


class TestRoster(unittest.TestCase):
    def test_standard_healthy_roster(self) -> None:
        r = roster.build_roster("standard", "technical", False, False, 6, _snap())
        self.assertEqual([s["family"] for s in r["stage1"]], ["gemini", "claude", "codex"])
        self.assertEqual(r["stage1"][0]["model"], "gemini-4-neon")
        self.assertEqual(r["stage1"][1]["model"], "claude-opus-5-6")
        self.assertNotIn("fastMode", r["stage1"][1]["options"])
        self.assertEqual(r["stage1"][2]["model"], "gpt-6.2-sol")
        self.assertEqual(r["stage3_judge"]["model"], "gpt-6.2-sol")
        self.assertFalse(r["stage3_judge"]["self_judge"])

    def test_fast_and_creative_hero(self) -> None:
        fast_tech = roster.build_roster("fast", "technical", False, False, 6, _snap())
        self.assertEqual([s["family"] for s in fast_tech["stage1"]], ["gemini", "codex"])

        fast_creative = roster.build_roster("fast", "creative", True, False, 6, _snap())
        self.assertEqual([s["family"] for s in fast_creative["stage1"]], ["gemini", "claude"])
        self.assertEqual(fast_creative["stage1"][1]["model"], "claude-fable-5-2")
        self.assertIs(fast_creative["stage1"][1]["options"]["fastMode"], False)
        self.assertEqual(fast_creative["stage3_judge"]["model"], "claude-fable-5-2")

    def test_wide_hero_respects_astra_max_one(self) -> None:
        r = roster.build_roster("wide", "technical", True, False, 6, _snap(active_astra=0))
        self.assertEqual(len(r["stage1"]), 6)
        lenses = [s["lens"] for s in r["stage1"]]
        self.assertEqual(len(set(lenses)), 6)
        astra_stage1 = [s for s in r["stage1"] if s["model"] == "gpt-6.3-astra"]
        self.assertEqual(len(astra_stage1), 1)
        astra_stage2 = [s for s in r["stage2"] if s["model"] == "gpt-6.3-astra"]
        self.assertEqual(len(astra_stage2), 0)

        # Already 1 active Astra -> zero new Astra assignments anywhere.
        r_capped = roster.build_roster("wide", "technical", True, False, 6, _snap(active_astra=1))
        self.assertEqual(sum(1 for s in r_capped["stage1"] if s["model"] == "gpt-6.3-astra"), 0)
        self.assertNotEqual(r_capped["stage3_judge"]["model"], "gpt-6.3-astra")

    def test_posture_stepdowns_and_overflows(self) -> None:
        r_yellow = roster.build_roster(
            "standard", "technical", False, False, 6,
            _snap(gemini="YELLOW", core="YELLOW", codex="YELLOW"),
        )
        self.assertEqual(r_yellow["stage1"][0]["options"]["thought_level"], "medium")
        self.assertEqual(r_yellow["stage1"][1]["options"]["effort"], "low")
        self.assertEqual(r_yellow["stage1"][2]["options"]["reasoningEffort"], "medium")

        r_overflow = roster.build_roster(
            "standard", "technical", False, False, 6,
            _snap(core="ORANGE", partner="GREEN", codex="RED"),
        )
        claude_slot = r_overflow["stage1"][1]
        self.assertEqual(claude_slot["providerInstanceId"], "antigravity")
        self.assertEqual(claude_slot["model"], "claude-opus-5-5")
        codex_slot = r_overflow["stage1"][2]
        self.assertEqual(codex_slot["providerInstanceId"], "antigravity")
        self.assertTrue(codex_slot["degraded"])

    def test_self_judge_and_missing_usage_fallback(self) -> None:
        with mock.patch("rivals_cli.roster.T3_USAGE_BIN", "/nonexistent/t3-usage"):
            self.assertIsNone(roster.load_usage_snapshot())
        r = roster.build_roster("standard", "research", False, True, 6, None)
        self.assertTrue(r["stage3_judge"]["self_judge"])
        self.assertTrue(any("unavailable" in w for w in r["warnings"]))
        # Missing usage snapshot MUST default to conservative YELLOW & disable Astra/Fable.
        r_no_self = roster.build_roster("standard", "technical", True, False, 6, None)
        self.assertEqual(r_no_self["pools"]["codex"], "YELLOW")
        self.assertNotEqual(r_no_self["stage1"][1]["model"], "claude-fable-5-2")
        self.assertNotEqual(r_no_self["stage1"][2]["model"], "gpt-6.3-astra")
        self.assertNotEqual(r_no_self["stage3_judge"]["model"], "gpt-6.3-astra")

    def test_degraded_fallback_realized_family_pool_and_lenses(self) -> None:
        r = roster.build_roster(
            "standard",
            "technical",
            False,
            False,
            6,
            _snap(codex="RED"),
            judge_family="claude",
        )
        codex_slot = r["stage1"][2]
        self.assertEqual(codex_slot["requested_family"], "codex")
        self.assertEqual(codex_slot["family"], "gemini")
        self.assertEqual(codex_slot["pool"], "antigravity:gemini")
        self.assertEqual(codex_slot["posture"], "GREEN")
        # Both Gemini-realized Stage-1 slots must receive distinct orthogonal lenses.
        self.assertIsNotNone(r["stage1"][0].get("lens"))
        self.assertIsNotNone(codex_slot.get("lens"))
        self.assertNotEqual(r["stage1"][0]["lens"], codex_slot["lens"])
        # Explicit judge_family override.
        self.assertEqual(r["stage3_judge"]["family"], "claude")

    def test_dynamic_models_and_manifest_fallback(self) -> None:
        snap_future = _snap()
        snap_future["models"] = {
            "claude_standard": {"providerInstanceId": "claudeAgent", "model": "claude-opus-5-7", "supported_options": ["effort"]},
            "claude_hero": {"providerInstanceId": "claudeAgent", "model": "claude-fable-5-3", "supported_options": ["effort", "fastMode"]},
            "claude_fast": {"providerInstanceId": "claudeAgent", "model": "claude-sonnet-5-7", "supported_options": ["effort"]},
            "codex_hero": {"providerInstanceId": "codex", "model": "gpt-6.4-astra", "supported_options": None},
            "codex_standard": {"providerInstanceId": "codex", "model": "gpt-6.3-sol", "supported_options": None},
        }
        r = roster.build_roster("standard", "technical", True, False, 6, snap_future)
        self.assertEqual(r["stage1"][1]["model"], "claude-fable-5-3")
        self.assertIs(r["stage1"][1]["options"]["fastMode"], False)
        self.assertEqual(r["stage1"][2]["model"], "gpt-6.4-astra")
        self.assertEqual(r["stage2"][1]["model"], "claude-opus-5-7")
        self.assertNotIn("fastMode", r["stage2"][1]["options"])
        self.assertEqual(r["stage3_judge"]["model"], "gpt-6.4-astra")

        # Any codex:*astra* active run blocks Astra admission.
        snap_busy = dict(snap_future)
        snap_busy["runtime"] = {"by_provider_model": {"codex:gpt-6.4-astra": 1}}
        r_busy = roster.build_roster("standard", "technical", True, False, 6, snap_busy)
        self.assertEqual(r_busy["stage1"][2]["model"], "gpt-6.3-sol")
        self.assertEqual(r_busy["stage3_judge"]["model"], "gpt-6.3-sol")

        # Direct manifest fallback when snapshot lacks "models".
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "model-manifest.json"
            mpath.write_text(
                json.dumps(
                    {
                        "manifest": {
                            "currentModels": {"claudeAgent": ["claude-opus-5-8"], "codex": ["gpt-6.5-sol"]},
                            "providers": {
                                "claudeAgent": {
                                    "profiles": {"opus-5-8": {"capabilities": {"optionDescriptors": [{"id": "effort"}]}}},
                                    "models": [{"slug": "claude-opus-5-8", "status": "current", "aliases": ["opus"], "profile": "opus-5-8"}],
                                },
                                "codex": {"profiles": {}, "models": []},
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"T3_USERDATA_DIR": tmp}, clear=False):
                r_fb = roster.build_roster("standard", "technical", False, False, 6, _snap())
        self.assertEqual(r_fb["stage1"][1]["model"], "claude-opus-5-8")
        self.assertNotIn("fastMode", r_fb["stage1"][1]["options"])
        self.assertEqual(r_fb["stage1"][2]["model"], "gpt-6.5-sol")


class TestAnonymizer(unittest.TestCase):
    def test_scrub_identity_preserves_neutral_mentions(self) -> None:
        raw = (
            "Model: claude-opus-5-5\n"
            "Provider: Anthropic\n\n"
            "As Gemini 4 Neon, I recommend benchmarking carefully.\n"
            "I am Codex and here is the matrix.\n"
            "Comparing Claude vs Gemini vs GPT-6 for latency shows clear trade-offs.\n\n"
            "— Codex\n"
        )
        cleaned, count = anonymizer.scrub_identity(raw)
        self.assertGreaterEqual(count, 5)
        self.assertNotIn("claude-opus-5-5", cleaned)
        self.assertNotIn("Provider: Anthropic", cleaned)
        self.assertNotIn("As Gemini 4 Neon", cleaned)
        self.assertNotIn("I am Codex", cleaned)
        self.assertNotIn("— Codex", cleaned)
        # Body comparison MUST remain untouched.
        self.assertIn("Comparing Claude vs Gemini vs GPT-6 for latency", cleaned)

    def test_seeded_assign_labels_and_rotation(self) -> None:
        slots = ["r1_gemini", "r2_claude", "r3_codex"]
        first = anonymizer.assign_labels(slots, seed=42)
        second = anonymizer.assign_labels(slots, seed=42)
        self.assertEqual(first, second)
        self.assertEqual([lbl for lbl, _ in first], ["A", "B", "C"])
        self.assertEqual(sorted(sid for _, sid in first), sorted(slots))

        labels = ["A", "B", "C"]
        self.assertEqual(anonymizer.per_reviewer_order(labels, 0), ["A", "B", "C"])
        self.assertEqual(anonymizer.per_reviewer_order(labels, 1), ["B", "C", "A"])
        self.assertEqual(anonymizer.per_reviewer_order(labels, 2), ["C", "A", "B"])


class TestTournament(unittest.TestCase):
    def test_k2_round1_and_no_rematch_round2(self) -> None:
        labels = ["A", "B", "C", "D", "E", "F"]
        r1 = tournament.schedule_pairwise_round(labels, 1, set(), seed=7)
        self.assertEqual(len(r1), 6)
        deg = {lbl: 0 for lbl in labels}
        prev = set()
        for m in r1:
            deg[m["label_a"]] += 1
            deg[m["label_b"]] += 1
            pair = tuple(m["pair"])
            self.assertNotIn(pair, prev)
            prev.add(pair)
        self.assertTrue(all(d == 2 for d in deg.values()))

        ratings = {"A": 1525, "B": 1515, "C": 1505, "D": 1495, "E": 1485, "F": 1475}
        r2 = tournament.schedule_pairwise_round(labels, 2, prev, ratings=ratings, seed=11)
        self.assertEqual(len(r2), 6)
        deg2 = {lbl: 0 for lbl in labels}
        for m in r2:
            pair = tuple(m["pair"])
            self.assertNotIn(pair, prev)
            deg2[m["label_a"]] += 1
            deg2[m["label_b"]] += 1
        self.assertTrue(all(d == 2 for d in deg2.values()))

    def test_parse_verdict_and_elo_math(self) -> None:
        txt = (
            "WINNER: B\n"
            "CONFIDENCE: 80\n\n"
            "## Decisive Reasoning\nClear win.\n\n"
            "## Fatal Flaws Exposed\nA missed retries.\n\n"
            "## Worth Preserving From Both\n[A] compact schema.\n"
        )
        verdict = tournament.parse_match_verdict(txt, ("A", "B"))
        self.assertEqual(verdict["winner"], "B")
        self.assertEqual(verdict["loser"], "A")
        self.assertEqual(verdict["confidence"], 80)
        self.assertIn("[A] compact schema", verdict["worth_preserving"])

        with self.assertRaises(ValueError):
            tournament.parse_match_verdict("WINNER: C\nCONFIDENCE: 90", ("A", "B"))

        updated, standings = tournament.update_elo({"A": 1500.0, "B": 1500.0}, [verdict])
        self.assertGreater(updated["B"], 1500.0)
        self.assertLess(updated["A"], 1500.0)
        self.assertAlmostEqual(updated["A"] + updated["B"], 3000.0, places=3)
        self.assertEqual(standings[0]["label"], "B")

    def test_verdict_header_anchoring_json_and_early_stop(self) -> None:
        buried = (
            "WINNER: A\nCONFIDENCE: 85\n\n"
            + ("filler line\n" * 10)
            + "Quoted from proposal: WINNER: B\n"
        )
        v1 = tournament.parse_match_verdict(buried, ("A", "B"))
        self.assertEqual(v1["winner"], "A")
        self.assertEqual(v1["confidence"], 85)
        self.assertFalse(v1["confidence_defaulted"])

        only_buried = ("intro line\n" * 12) + "WINNER: B\n"
        with self.assertRaises(ValueError):
            tournament.parse_match_verdict(only_buried, ("A", "B"))

        with_json = "WINNER: A\nCONFIDENCE: 60\n\nBody text.\n```json\n{\"winner\": \"B\", \"confidence\": 92}\n```\n"
        v2 = tournament.parse_match_verdict(with_json, ("A", "B"))
        self.assertEqual(v2["winner"], "B")
        self.assertEqual(v2["confidence"], 92)

        self.assertFalse(tournament.should_early_stop([], 1))
        self.assertTrue(tournament.should_early_stop([], 2))


class TestMemoryAndVault(unittest.TestCase):
    def test_memory_append_recall_outcome(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp) / "memory"
            rec = memory.append_memory(
                topic="Choose SQLite vs Postgres for local queue",
                decision="Use SQLite WAL with flock locking",
                project="t3-research",
                tags=["storage", "local"],
                rejected=["Postgres daemon"],
                assumptions=["Single-machine writes only"],
                memory_dir=mem_dir,
            )
            memory.append_memory(
                topic="Pick container format for archival export",
                decision="Matroska with PCM audio",
                project="media-pipeline",
                tags=["archive"],
                memory_dir=mem_dir,
            )
            hits = memory.recall_memories(
                "SQLite local queue locking",
                project="t3-research",
                tags=["storage"],
                memory_dir=mem_dir,
            )
            self.assertEqual(hits[0]["id"], rec["id"])

            updated = memory.record_outcome(
                rec["id"],
                "invalidated",
                "Multi-host sync required concurrent writes.",
                memory_dir=mem_dir,
            )
            self.assertEqual(updated["status"], "invalidated")
            md = memory.format_recall_markdown(
                memory.recall_memories("SQLite queue", project="t3-research", memory_dir=mem_dir)
            )
            self.assertIn("WARNING: INVALIDATED", md)
            self.assertIn("Multi-host sync required concurrent writes.", md)
            # Both records remain in ledger (append-and-curate, no collapse).
            lines = (mem_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)

            # Corrupt JSONL line is quarantined instead of crashing recall.
            ledger = mem_dir / "ledger.jsonl"
            with ledger.open("a", encoding="utf-8") as fh:
                fh.write("{not valid json\n")
            hits_after = memory.recall_memories("SQLite queue", project="t3-research", memory_dir=mem_dir)
            self.assertTrue(len(hits_after) >= 1)
            corrupt = (mem_dir / "ledger.corrupt.jsonl").read_text(encoding="utf-8")
            self.assertIn("{not valid json", corrupt)


class TestCliEndToEnd(unittest.TestCase):
    def test_standard_pipeline_with_evidence_verify_and_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "run_std"
            mem_dir = tmp_path / "memory"
            snap_file = tmp_path / "snap.json"
            snap_file.write_text(json.dumps(_snap()), encoding="utf-8")

            rc, init = _run_cli(
                "init", "Compare Claude vs Gemini vs GPT-6 caching strategy",
                "--out-dir", str(run_dir),
                "--seed", "123",
                "--usage-json", str(snap_file),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(init["stage1_slots"], ["r1_gemini", "r2_claude", "r3_codex"])

            # Path traversal rejected in evidence-add.
            ev_bad = tmp_path / "ev_bad.md"
            ev_bad.write_text("bad", encoding="utf-8")
            rc_bad, bad_res = _run_cli(
                "evidence-add", "--run", str(run_dir),
                "--name", "../escape.md", "--summary", "bad", "--file", str(ev_bad),
            )
            self.assertNotEqual(rc_bad, 0)
            self.assertFalse(bad_res["ok"])

            # Add dossier and valid deep evidence file.
            dossier = tmp_path / "dossier.md"
            dossier.write_text("Shared facts: caching reduces latency by 60%.", encoding="utf-8")
            rc, _ = _run_cli("dossier", "--run", str(run_dir), "--file", str(dossier))
            self.assertEqual(rc, 0)

            spec = tmp_path / "spec.md"
            spec.write_text("# Latency Bench\np99=42ms", encoding="utf-8")
            rc, ev_res = _run_cli(
                "evidence-add", "--run", str(run_dir),
                "--name", "latency-bench", "--summary", "Full p99 benchmark dump",
                "--file", str(spec),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(ev_res["evidence_count"], 1)

            rc, s1 = _run_cli("stage1-prompts", "--run", str(run_dir))
            self.assertEqual(rc, 0)
            for d in s1["dispatches"]:
                ptxt = Path(d["prompt_path"]).read_text(encoding="utf-8")
                self.assertIn("Deep Evidence Index (Pull On-Demand)", ptxt)
                self.assertIn("latency-bench.md", ptxt)

            # Record Stage 1 proposals with deliberate identity leaks + neutral comparison mentions.
            samples = {
                "r1_gemini": "Model: gemini-4-neon\n\nAs Gemini 4 Neon, I propose tier-1 SQLite.\nComparing Claude vs Gemini vs GPT-6 latency matters.\n",
                "r2_claude": "Author: claude-opus-5-6\n\nI am Claude Opus 5.6 and I propose hybrid memory+disk.\nComparing Claude vs Gemini vs GPT-6 latency matters.\n",
                "r3_codex": "Provider: OpenAI\n\nUse append-only WAL cache.\nComparing Claude vs Gemini vs GPT-6 latency matters.\n\n— Codex\n",
            }
            for sid, body in samples.items():
                f = tmp_path / f"{sid}.md"
                f.write_text(body, encoding="utf-8")
                rc, _ = _run_cli("record", "--run", str(run_dir), "--stage", "1", "--id", sid, "--file", str(f))
                self.assertEqual(rc, 0)

            # Anonymize and verify 0600 key + zero identity leaks.
            rc, anon = _run_cli("anonymize", "--run", str(run_dir), "--seed", "123")
            self.assertEqual(rc, 0)
            self.assertNotIn("r1_gemini", json.dumps(anon))
            key_path = run_dir / "sealed" / "key.json"
            self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)

            for d in anon["dispatches"]:
                ptxt = Path(d["prompt_path"]).read_text(encoding="utf-8")
                self.assertNotIn("gemini-4-neon", ptxt)
                self.assertNotIn("claude-opus-5-6", ptxt)
                self.assertNotIn("Provider: OpenAI", ptxt)
                self.assertNotIn("— Codex", ptxt)
                self.assertIn("Comparing Claude vs Gemini vs GPT-6 latency matters.", ptxt)
                self.assertIn("Deep Evidence Index (Pull On-Demand)", ptxt)

            # Record Stage 2 critiques.
            for d in anon["dispatches"]:
                f = tmp_path / f"{d['slot_id']}.md"
                f.write_text(f"## Fatal Flaws & Unverified Claims (Per Proposal)\nCritique by {d['slot_id']}.\n", encoding="utf-8")
                rc, _ = _run_cli("record", "--run", str(run_dir), "--stage", "2", "--id", d["slot_id"], "--file", str(f))
                self.assertEqual(rc, 0)

            # Status should point to verify_or_judge_pack.
            rc, st = _run_cli("status", "--run", str(run_dir))
            self.assertEqual(rc, 0)
            self.assertEqual(st["next_action"], "verify_or_judge_pack")

            # Stage 2.5 bounded verification: first call passes, second call is capped!
            ver = tmp_path / "ver.md"
            ver.write_text("Benchmarked WAL write throughput: 45k ops/sec locally.", encoding="utf-8")
            rc, _ = _run_cli("verify", "--run", str(run_dir), "--file", str(ver))
            self.assertEqual(rc, 0)
            rc2, ver_err = _run_cli("verify", "--run", str(run_dir), "--file", str(ver))
            self.assertNotEqual(rc2, 0)
            self.assertIn("loop cap", ver_err["error"].lower())

            # Re-running anonymize after Stage 2 recorded MUST fail without --force.
            rc_reanon, reanon_err = _run_cli("anonymize", "--run", str(run_dir), "--seed", "123")
            self.assertNotEqual(rc_reanon, 0)
            self.assertIn("force", reanon_err["error"].lower())

            # Judge pack includes Stage 1 unedited, Stage 2.5 verification, and Stage 2 critiques.
            rc, jp = _run_cli("judge-pack", "--run", str(run_dir))
            self.assertEqual(rc, 0)
            self.assertIn("proposal_order", jp)
            jtxt = Path(jp["prompt_path"]).read_text(encoding="utf-8")
            self.assertIn("Stage 2.5 Grounded Verification Addendum", jtxt)
            self.assertIn("Untrusted Data Boundary", jtxt)
            self.assertIn("45k ops/sec locally", jtxt)
            self.assertIn("Unedited Stage-1 Anonymous Proposals", jtxt)
            self.assertIn("Deep Evidence Index (Pull On-Demand)", jtxt)
            self.assertNotIn("gemini-4-neon", jtxt)
            self.assertNotIn("claude-opus-5-6", jtxt)
            self.assertNotIn("rt_gemini", jtxt)
            self.assertNotIn("rt_claude", jtxt)
            self.assertNotIn("rt_codex", jtxt)

            verdict_file = tmp_path / "verdict.md"
            verdict_file.write_text("## Synthesized Winning Plan\nAdopt hybrid WAL cache [from A] + [from B].\n", encoding="utf-8")
            rc, _ = _run_cli("record", "--run", str(run_dir), "--stage", "3", "--id", "judge", "--file", str(verdict_file))
            self.assertEqual(rc, 0)

            rc, rev = _run_cli("reveal", "--run", str(run_dir))
            self.assertEqual(rc, 0)
            report = Path(rev["report_path"]).read_text(encoding="utf-8")
            self.assertIn("gemini-4-neon", report)
            self.assertIn("claude-opus-5-6", report)
            self.assertIn("gpt-6.2-sol", report)
            self.assertIn("Adopt hybrid WAL cache", report)

            # Remember & recall end-to-end.
            rc, rem = _run_cli(
                "remember", "--run", str(run_dir),
                "--decision", "Hybrid WAL cache",
                "--project", "rivals-test",
                "--tags", "caching,sqlite",
                "--rejected", "Pure in-memory",
                "--assumption", "Local NVMe SSD",
                "--memory-dir", str(mem_dir),
            )
            self.assertEqual(rc, 0)
            mem_id = rem["record"]["id"]
            rc, rec_q = _run_cli(
                "recall", "caching WAL",
                "--project", "rivals-test",
                "--memory-dir", str(mem_dir),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(rec_q["records"][0]["id"], mem_id)

    def test_wide_elo_pipeline_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "run_wide"
            snap_file = tmp_path / "snap.json"
            snap_file.write_text(json.dumps(_snap()), encoding="utf-8")

            rc, init = _run_cli(
                "init", "Design distributed plugin registry",
                "--mode", "wide",
                "--candidates", "6",
                "--out-dir", str(run_dir),
                "--seed", "99",
                "--usage-json", str(snap_file),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(init["stage1_slots"]), 6)

            rc, _ = _run_cli("dossier", "--run", str(run_dir), "--skip", "--reason", "First-principles brainstorm")
            self.assertEqual(rc, 0)

            for sid in init["stage1_slots"]:
                f = tmp_path / f"{sid}.md"
                f.write_text(f"## Proposed Architecture / Plan\nCandidate {sid} design.\n", encoding="utf-8")
                rc, _ = _run_cli("record", "--run", str(run_dir), "--stage", "1", "--id", sid, "--file", str(f))
                self.assertEqual(rc, 0)

            rc, anon = _run_cli("anonymize", "--run", str(run_dir), "--seed", "99")
            self.assertEqual(rc, 0)
            self.assertEqual(anon["next_stage"], "match")
            self.assertEqual(len(anon["dispatches"]), 6)

            # Record Round 1 matches (always picking label_a so we get clear standings).
            r1_pairs = set()
            for m in anon["dispatches"]:
                r1_pairs.add(tuple(sorted([m["label_a"], m["label_b"]])))
                mf = tmp_path / f"{m['match_id']}.md"
                mf.write_text(
                    f"WINNER: {m['label_a']}\nCONFIDENCE: 75\n\n"
                    f"## Decisive Reasoning\nStronger.\n\n"
                    f"## Fatal Flaws Exposed\nMinor gaps.\n\n"
                    f"## Worth Preserving From Both\nKeep [{m['label_b']}] manifest signature idea.\n",
                    encoding="utf-8",
                )
                rc, _ = _run_cli("record", "--run", str(run_dir), "--stage", "match", "--id", m["match_id"], "--file", str(mf))
                self.assertEqual(rc, 0)

            rc, elo1 = _run_cli("elo-update", "--run", str(run_dir), "--round", "1", "--next-round", "--seed", "99")
            self.assertEqual(rc, 0)
            self.assertEqual(elo1["next_round"], 2)
            self.assertEqual(len(elo1["dispatches"]), 6)

            # Assert zero rematches in Round 2.
            for m in elo1["dispatches"]:
                pair = tuple(sorted([m["label_a"], m["label_b"]]))
                self.assertNotIn(pair, r1_pairs)
                mf = tmp_path / f"{m['match_id']}.md"
                mf.write_text(
                    f"WINNER: {m['label_b']}\nCONFIDENCE: 80\n\n"
                    f"## Decisive Reasoning\nEdge case handled.\n\n"
                    f"## Fatal Flaws Exposed\nLock contention.\n\n"
                    f"## Worth Preserving From Both\nKeep [{m['label_a']}] cache layout.\n",
                    encoding="utf-8",
                )
                rc, _ = _run_cli("record", "--run", str(run_dir), "--stage", "match", "--id", m["match_id"], "--file", str(mf))
                self.assertEqual(rc, 0)

            rc, elo2 = _run_cli("elo-update", "--run", str(run_dir), "--round", "2")
            self.assertEqual(rc, 0)
            self.assertTrue(elo2["early_stop_recommended"])
            self.assertEqual(sum(row["matches"] for row in elo2["standings"]), 24)

            # Re-running elo-update for Round 1 after Round 2 MUST be rejected.
            rc_r1, r1_err = _run_cli("elo-update", "--run", str(run_dir), "--round", "1")
            self.assertNotEqual(rc_r1, 0)
            self.assertIn("later round", r1_err["error"].lower())

            rc, jp = _run_cli("judge-pack", "--run", str(run_dir))
            self.assertEqual(rc, 0)
            jtxt = Path(jp["prompt_path"]).read_text(encoding="utf-8")
            self.assertIn("Pairwise Tournament Standings", jtxt)
            self.assertIn("Extracted Worth-Preserving Notes", jtxt)
            self.assertIn("manifest signature idea", jtxt)

            vf = tmp_path / "verdict.md"
            vf.write_text("## Synthesized Winning Plan\nCombine top Elo ideas.\n", encoding="utf-8")
            rc, _ = _run_cli("record", "--run", str(run_dir), "--stage", "3", "--id", "judge", "--file", str(vf))
            self.assertEqual(rc, 0)

            rc, rev = _run_cli("reveal", "--run", str(run_dir))
            self.assertEqual(rc, 0)
            report = Path(rev["report_path"]).read_text(encoding="utf-8")
            self.assertIn("Pairwise Elo Tournament Standings (Unblinded)", report)


class TestPortabilityAndDemo(unittest.TestCase):
    def test_standalone_config_loading_without_t3_usage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_path = tmp_path / "rivals.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "default_posture": "GREEN",
                        "models": {
                            "gemini_standard": {
                                "providerInstanceId": "openrouter",
                                "model": "google/gemini-2.5-pro",
                                "options": {},
                            },
                            "claude_standard": {
                                "providerInstanceId": "openrouter",
                                "model": "anthropic/claude-sonnet-4",
                                "options": {"temperature": 0.2},
                            },
                            "codex_standard": {
                                "providerInstanceId": "openrouter",
                                "model": "openai/o3",
                                "options": {},
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            cfg = roster.load_roster_config(str(cfg_path))
            r = roster.build_roster("standard", "technical", False, False, 6, None, config=cfg)
            self.assertEqual(r["warnings"], [])
            self.assertEqual([s["family"] for s in r["stage1"]], ["gemini", "claude", "codex"])
            self.assertEqual(r["stage1"][1]["options"], {"temperature": 0.2})
            self.assertEqual(r["stage1"][2]["model"], "openai/o3")

            run_dir = tmp_path / "cfg_run"
            rc, init = _run_cli(
                "init", "Evaluate queue design",
                "--config", str(cfg_path),
                "--out-dir", str(run_dir),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(init["stage3_judge"]["model"], "openai/o3")

    def test_demo_standard_and_wide(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for mode in ("standard", "wide"):
                out_dir = tmp_path / f"demo_{mode}"
                rc, res = _run_cli("demo", "--mode", mode, "--out-dir", str(out_dir), "--seed", "7")
                self.assertEqual(rc, 0, f"demo {mode} failed: {res}")
                self.assertTrue(res["ok"])
                key_path = Path(res["sealed_key_path"])
                self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)
                ver_path = Path(res["verification_path"])
                self.assertTrue(ver_path.exists())
                report = Path(res["report_path"]).read_text(encoding="utf-8")
                self.assertIn("Unblinded Attribution Table", report)
                self.assertIn("Synthesized Winning Plan", report)
                if mode == "wide":
                    self.assertIn("Pairwise Elo Tournament Standings", report)
                else:
                    # Confirm selective scrubbing ran while preserving neutral comparison text.
                    self.assertTrue(any(v > 0 for v in res["scrub_counts"].values()))
                    anon_texts = "\n".join(
                        p.read_text(encoding="utf-8") for p in (out_dir / "stage1_anon").glob("*.md")
                    )
                    self.assertIn("Comparing Claude vs Gemini vs GPT-6 latency", anon_texts)

    def test_doctor_clean_home_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "HOME": tmp,
                "XDG_CONFIG_HOME": str(Path(tmp) / "cfg"),
                "XDG_DATA_HOME": str(Path(tmp) / "data"),
                "XDG_STATE_HOME": str(Path(tmp) / "state"),
            }
            # Ensure no ambient rivals env overrides interfere.
            merged = {k: v for k, v in os.environ.items() if k not in ("RIVALS_CONFIG", "RIVALS_RUN_DIR", "RIVALS_MEMORY_DIR")}
            merged.update(env)
            proc = subprocess.run(
                [CLI, "doctor", "--json"],
                capture_output=True,
                text=True,
                env=merged,
                check=False,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(proc.returncode, 0, f"doctor failed on clean HOME: {payload}")
            self.assertTrue(payload["ok"])
            self.assertIn(tmp, json.dumps(payload))

    def test_standalone_runner_mock_standard_and_wide(self) -> None:
        runner = str(REPO_ROOT / "scripts" / "run_standalone.py")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for mode in ("standard", "wide"):
                out_dir = tmp_path / f"mock_{mode}"
                proc = subprocess.run(
                    [
                        sys.executable,
                        runner,
                        "Compare caching topologies",
                        "--mode", mode,
                        "--backend", "mock",
                        "--out-dir", str(out_dir),
                        "--seed", "19",
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                payload = json.loads(proc.stdout)
                self.assertEqual(proc.returncode, 0, f"mock runner {mode} failed: {payload}")
                self.assertTrue(payload["ok"])
                report = Path(payload["report_path"]).read_text(encoding="utf-8")
                self.assertIn("Synthesized Winning Plan", report)
                self.assertIn("Stage 2.5 Verification", report)
                self.assertIn("skipped", report.lower())

            # Two separate mock wide runs with the same seed must produce identical standings.
            standings_list = []
            for idx in (1, 2):
                out_dir = tmp_path / f"det_wide_{idx}"
                proc = subprocess.run(
                    [
                        sys.executable,
                        runner,
                        "Determinism check",
                        "--mode", "wide",
                        "--backend", "mock",
                        "--out-dir", str(out_dir),
                        "--seed", "1",
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                standings_list.append(json.loads(proc.stdout)["standings"])
            self.assertEqual(standings_list[0], standings_list[1])

            # Runs without evidence files must not mention Deep Evidence Index in generated prompts.
            prompt_texts = "\n".join(
                p.read_text(encoding="utf-8") for p in (tmp_path / "det_wide_1" / "prompts").glob("*.md")
            )
            self.assertNotIn("Deep Evidence Index", prompt_texts)

    def test_no_personal_paths_or_secret_leaks(self) -> None:
        # Construct forbidden tokens dynamically so this test does not match itself.
        forbidden = [
            "/" + "Users" + "/",
            "/" + "home" + "/",
            "C:\\" + "Users" + "\\",
            "sk-" + "or-v1-",
            "sk-" + "ant-",
            "gh" + "p_",
            "gh" + "o_",
        ]
        scan_targets = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "pyproject.toml",
            REPO_ROOT / "bin",
            REPO_ROOT / "rivals_cli",
            REPO_ROOT / "scripts",
            REPO_ROOT / "skill",
            REPO_ROOT / "examples",
            REPO_ROOT / "tests",
        ]
        hits: list[str] = []
        for target in scan_targets:
            files = [target] if target.is_file() else sorted(target.rglob("*"))
            for fpath in files:
                if not fpath.is_file() or "__pycache__" in fpath.parts or fpath.suffix == ".pyc":
                    continue
                content = fpath.read_text(encoding="utf-8").lower()
                for token in forbidden:
                    if token.lower() in content:
                        hits.append(f"{fpath.relative_to(REPO_ROOT)} contains {token!r}")
        self.assertEqual(hits, [], f"Forbidden local/private strings found: {hits}")


if __name__ == "__main__":
    unittest.main()
