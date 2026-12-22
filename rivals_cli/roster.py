"""Model roster construction grounded in t3-usage clearinghouse postures."""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

# Optional explicit path override (also patchable in unit tests).
T3_USAGE_BIN: str | None = None

VALID_POSTURES = ("GREEN", "YELLOW", "ORANGE", "RED")

DEFAULT_MODELS: dict[str, dict[str, Any]] = {
    "claude_standard": {
        "providerInstanceId": "claudeAgent",
        "model": "claude-opus-5-6",
        "supported_options": ["effort"],
    },
    "claude_hero": {
        "providerInstanceId": "claudeAgent",
        "model": "claude-fable-5-2",
        "supported_options": ["effort", "fastMode"],
    },
    "claude_fast": {
        "providerInstanceId": "claudeAgent",
        "model": "claude-sonnet-5-6",
        "supported_options": ["effort"],
    },
    "partner_claude": {
        "providerInstanceId": "antigravity",
        "model": "claude-opus-5-5",
        "supported_options": None,
    },
    "gemini_standard": {
        "providerInstanceId": "antigravity",
        "model": "gemini-4-neon",
        "supported_options": None,
    },
    "codex_hero": {
        "providerInstanceId": "codex",
        "model": "gpt-6.3-astra",
        "supported_options": None,
    },
    "codex_standard": {
        "providerInstanceId": "codex",
        "model": "gpt-6.2-sol",
        "supported_options": None,
    },
}

_CLAUDE_TIERS = (
    ("claude_standard", "opus"),
    ("claude_hero", "fable"),
    ("claude_fast", "sonnet"),
)
_CODEX_TIERS = (
    ("codex_hero", "astra"),
    ("codex_standard", "sol"),
)

ORTHOGONAL_LENSES: list[str] = [
    "First-Principles Minimalism",
    "Maximum Reliability & Fault Tolerance",
    "Performance & Cost Efficiency",
    "Unconventional / Clean-Slate",
    "Incremental & Migration-Safe",
    "Long-Term Scalability & Extensibility",
    "Adversarial Security & Failure-First",
    "Operator / DX Ergonomics",
    "Ecosystem & Standards Alignment",
    "Rapid Prototyping & Reversible Decisions",
]

VALID_MODES = ("standard", "fast", "wide")
VALID_DOMAINS = ("technical", "creative", "research")
WIDE_MIN_CANDIDATES = 5
WIDE_MAX_CANDIDATES = 10


def _resolve_t3_usage_bin() -> str | None:
    if T3_USAGE_BIN is not None:
        return T3_USAGE_BIN
    found = shutil.which("t3-usage")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "t3-usage"
    return str(candidate) if candidate.exists() else None


def discover_config_path(config_path: str | None = None) -> Path | None:
    """Locate an optional standalone rivals JSON roster configuration file."""
    if config_path is not None:
        explicit = Path(config_path).expanduser().resolve()
        if not explicit.exists():
            raise FileNotFoundError(f"Config file not found: {explicit}")
        return explicit

    env_cfg = os.environ.get("RIVALS_CONFIG")
    if env_cfg:
        env_path = Path(env_cfg).expanduser().resolve()
        if not env_path.exists():
            raise FileNotFoundError(f"RIVALS_CONFIG file not found: {env_path}")
        return env_path

    cwd_cfg = Path.cwd() / "rivals.json"
    if cwd_cfg.exists():
        return cwd_cfg.resolve()

    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_cfg).expanduser() if xdg_cfg else (Path.home() / ".config")
    home_cfg = base / "rivals" / "config.json"
    if home_cfg.exists():
        return home_cfg.resolve()

    return None


def load_roster_config(config_path: str | None = None) -> dict[str, Any] | None:
    """Load an optional standalone roster config JSON object, if present."""
    path = discover_config_path(config_path)
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in config file: {path}")
    return data


def load_usage_snapshot(usage_json_path: str | None = None) -> dict[str, Any] | None:
    """Load a t3-usage JSON snapshot from file or by executing t3-usage --json."""
    if usage_json_path is not None:
        raw = Path(usage_json_path).read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {usage_json_path}")
        return data

    usage_bin = _resolve_t3_usage_bin()
    if not usage_bin or not Path(usage_bin).exists():
        return None

    try:
        proc = subprocess.run(
            [usage_bin, "--json"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None

    return data if isinstance(data, dict) else None


def _version_key(slug: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", slug)
    return tuple(int(n) for n in nums) if nums else (0,)


def _supported_options(entry: dict[str, Any] | None, profiles: dict[str, Any]) -> list[str] | None:
    if not isinstance(entry, dict):
        return None
    prof_name = entry.get("profile")
    prof = profiles.get(prof_name) if isinstance(prof_name, str) else None
    caps = prof.get("capabilities") if isinstance(prof, dict) else None
    descs = caps.get("optionDescriptors") if isinstance(caps, dict) else None
    if not isinstance(descs, list):
        return None
    return [str(d["id"]) for d in descs if isinstance(d, dict) and d.get("id")]


def _manifest_models() -> dict[str, dict[str, Any]]:
    resolved = copy.deepcopy(DEFAULT_MODELS)
    raw_dir = os.environ.get("T3_USERDATA_DIR")
    base = Path(raw_dir).expanduser() if raw_dir else Path.home() / ".t3" / "userdata"
    mpath = base / "model-manifest.json"
    try:
        doc = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return resolved
    if not isinstance(doc, dict):
        return resolved
    manifest = doc.get("manifest") if isinstance(doc.get("manifest"), dict) else doc
    current_map = manifest.get("currentModels") if isinstance(manifest.get("currentModels"), dict) else {}
    providers = manifest.get("providers") if isinstance(manifest.get("providers"), dict) else {}

    cl_doc = providers.get("claudeAgent") if isinstance(providers.get("claudeAgent"), dict) else {}
    cl_models = [m for m in (cl_doc.get("models") or []) if isinstance(m, dict) and isinstance(m.get("slug"), str)]
    cl_profiles = cl_doc.get("profiles") if isinstance(cl_doc.get("profiles"), dict) else {}
    cl_current = [str(s) for s in (current_map.get("claudeAgent") or []) if isinstance(s, str)]
    cl_by_slug = {m["slug"]: m for m in cl_models}
    for tier_key, alias in _CLAUDE_TIERS:
        hits = [
            m
            for m in cl_models
            if m.get("status") == "current"
            and isinstance(m.get("aliases"), list)
            and any(isinstance(a, str) and a.lower() == alias for a in m["aliases"])
        ]
        chosen_entry: dict[str, Any] | None = None
        chosen_slug: str | None = None
        if hits:
            chosen_entry = max(hits, key=lambda m: (_version_key(m["slug"]), m["slug"]))
            chosen_slug = chosen_entry["slug"]
        else:
            pat = re.compile(rf"(?:^|-){re.escape(alias)}(?:$|-)", re.IGNORECASE)
            pool = set(cl_current) | {m["slug"] for m in cl_models if m.get("status") == "current"}
            matches = [s for s in pool if pat.search(s)]
            if matches:
                chosen_slug = max(matches, key=lambda s: (_version_key(s), s))
                chosen_entry = cl_by_slug.get(chosen_slug)
        if chosen_slug:
            resolved[tier_key] = {
                "providerInstanceId": "claudeAgent",
                "model": chosen_slug,
                "supported_options": _supported_options(chosen_entry, cl_profiles),
            }

    cx_doc = providers.get("codex") if isinstance(providers.get("codex"), dict) else {}
    cx_models = [m for m in (cx_doc.get("models") or []) if isinstance(m, dict) and isinstance(m.get("slug"), str)]
    cx_profiles = cx_doc.get("profiles") if isinstance(cx_doc.get("profiles"), dict) else {}
    cx_current = [str(s) for s in (current_map.get("codex") or []) if isinstance(s, str)]
    cx_by_slug = {m["slug"]: m for m in cx_models}
    cx_pool = set(cx_current) | {m["slug"] for m in cx_models if m.get("status") == "current"}
    for tier_key, token in _CODEX_TIERS:
        pat = re.compile(rf"(?:^|-){re.escape(token)}(?:$|-)", re.IGNORECASE)
        matches = [s for s in cx_pool if pat.search(s)]
        if matches:
            chosen_slug = max(matches, key=lambda s: (_version_key(s), s))
            resolved[tier_key] = {
                "providerInstanceId": "codex",
                "model": chosen_slug,
                "supported_options": _supported_options(cx_by_slug.get(chosen_slug), cx_profiles),
            }

    return resolved


def _resolve_models(snapshot: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    raw_models = snapshot.get("models") if isinstance(snapshot, dict) else None
    if isinstance(raw_models, dict) and raw_models:
        resolved = copy.deepcopy(DEFAULT_MODELS)
        for tier_key in DEFAULT_MODELS:
            entry = raw_models.get(tier_key)
            if isinstance(entry, dict) and isinstance(entry.get("model"), str) and entry["model"].strip():
                sup = entry.get("supported_options")
                resolved[tier_key] = {
                    "providerInstanceId": str(entry.get("providerInstanceId") or resolved[tier_key]["providerInstanceId"]),
                    "model": entry["model"].strip(),
                    "supported_options": [str(x) for x in sup] if isinstance(sup, list) else None,
                }
        return resolved
    return _manifest_models()


def _apply_config_models(
    resolved: dict[str, dict[str, Any]],
    config: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    if not isinstance(config, dict):
        return resolved
    raw_models = config.get("models")
    if not isinstance(raw_models, dict):
        return resolved
    updated = copy.deepcopy(resolved)
    for tier_key, entry in raw_models.items():
        if tier_key not in updated or not isinstance(entry, dict):
            continue
        model_val = entry.get("model")
        if not (isinstance(model_val, str) and model_val.strip()):
            continue
        sup = entry.get("supported_options")
        merged: dict[str, Any] = {
            "providerInstanceId": str(entry.get("providerInstanceId") or updated[tier_key]["providerInstanceId"]),
            "model": model_val.strip(),
            "supported_options": [str(x) for x in sup] if isinstance(sup, list) else None,
        }
        if isinstance(entry.get("options"), dict):
            merged["default_options"] = dict(entry["options"])
        if isinstance(entry.get("family"), str) and entry["family"].strip():
            merged["family"] = entry["family"].strip().lower()
        updated[tier_key] = merged
    return updated


def _filter_options(tier_entry: dict[str, Any] | None, options: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(tier_entry, dict):
        return dict(options)
    if isinstance(tier_entry.get("default_options"), dict):
        return dict(tier_entry["default_options"])
    supported = tier_entry.get("supported_options")
    if isinstance(supported, list):
        allowed = set(supported)
        return {k: v for k, v in options.items() if k in allowed}
    return dict(options)


def _realized_family(model: str) -> str:
    low = model.strip().lower()
    if low.startswith("google/"):
        return "gemini"
    if low.startswith("anthropic/"):
        return "claude"
    if low.startswith("openai/"):
        return "codex"
    tail = low.rsplit("/", 1)[-1]
    if tail.startswith("gemini"):
        return "gemini"
    if tail.startswith("claude"):
        return "claude"
    if tail.startswith(("gpt-", "codex", "o1", "o3", "o4")):
        return "codex"
    return "unknown"


def _entry_family(tier_entry: dict[str, Any] | None, model: str) -> str:
    if isinstance(tier_entry, dict):
        explicit = tier_entry.get("family")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip().lower()
    return _realized_family(model)


def _extract_pools(
    snapshot: dict[str, Any] | None,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, str], int, list[str]]:
    """Return (pool_postures, active_astra_count, warnings)."""
    warnings: list[str] = []
    default_pools = {
        "antigravity:gemini": "GREEN",
        "antigravity:partner_claude": "GREEN",
        "claudeAgent:core": "GREEN",
        "claudeAgent:fable": "GREEN",
        "codex": "GREEN",
    }
    if snapshot is None:
        if isinstance(config, dict):
            base_posture = str(config.get("default_posture", "GREEN")).upper()
            if base_posture not in VALID_POSTURES:
                warnings.append(
                    f"Invalid default_posture {base_posture!r} in config; using GREEN."
                )
                base_posture = "GREEN"
            pools = {k: base_posture for k in default_pools}
            cfg_pools = config.get("pools")
            if isinstance(cfg_pools, dict):
                for pool_id in default_pools:
                    override = cfg_pools.get(pool_id)
                    if isinstance(override, str) and override.upper() in VALID_POSTURES:
                        pools[pool_id] = override.upper()
            return pools, 0, warnings
        warnings.append(
            "t3-usage snapshot unavailable; assuming conservative YELLOW postures (Astra/Fable disabled)."
        )
        return {k: "YELLOW" for k in default_pools}, 1, warnings

    raw_pools = snapshot.get("pools") or {}
    pools: dict[str, str] = {}
    for pool_id in default_pools:
        entry = raw_pools.get(pool_id)
        if isinstance(entry, dict) and isinstance(entry.get("posture"), str):
            pools[pool_id] = entry["posture"].upper()
        else:
            pools[pool_id] = "YELLOW"
            warnings.append(f"Pool {pool_id} missing from t3-usage snapshot; assuming YELLOW.")

    runtime = snapshot.get("runtime") or {}
    if runtime.get("available", True) is False:
        active_astra = 1
        warnings.append("t3-usage runtime occupancy unavailable; disabling Astra admission.")
    else:
        by_pm = runtime.get("by_provider_model") or {}
        active_astra = sum(
            int(v or 0)
            for k, v in by_pm.items()
            if isinstance(k, str) and k.startswith("codex:") and "astra" in k.lower()
        )
    return pools, active_astra, warnings


def _pick_healthy_fallback(
    pools: dict[str, str],
    candidates: list[tuple[str, str, str, dict[str, Any], dict[str, Any]]],
) -> tuple[str, str, str, str, dict[str, Any]] | None:
    """Pick first candidate (provider, model, pool, base_opts, yellow_opts) whose pool != RED."""
    for provider, model, pool, base_opts, yellow_opts in candidates:
        posture = pools[pool]
        if posture != "RED":
            opts = dict(yellow_opts if posture in ("YELLOW", "ORANGE") else base_opts)
            return provider, model, pool, posture, opts
    return None


def _gemini_slot(
    slot_id: str,
    pools: dict[str, str],
    warnings: list[str],
    *,
    models: dict[str, dict[str, Any]],
    lens: str | None = None,
) -> dict[str, Any]:
    posture = pools["antigravity:gemini"]
    degraded = False
    pool_used = "antigravity:gemini"
    posture_used = posture
    note = f"antigravity:gemini is {posture}"
    gm_e = models["gemini_standard"]
    cf_e = models["claude_fast"]
    cs_e = models["codex_standard"]
    pt_e = models["partner_claude"]
    if posture == "RED":
        fb = _pick_healthy_fallback(
            pools,
            [
                (cf_e["providerInstanceId"], cf_e["model"], "claudeAgent:core", _filter_options(cf_e, {"effort": "high"}), _filter_options(cf_e, {"effort": "medium"})),
                (cs_e["providerInstanceId"], cs_e["model"], "codex", _filter_options(cs_e, {"reasoningEffort": "high"}), _filter_options(cs_e, {"reasoningEffort": "medium"})),
                (pt_e["providerInstanceId"], pt_e["model"], "antigravity:partner_claude", _filter_options(pt_e, {"thought_level": "medium"}), _filter_options(pt_e, {"thought_level": "low"})),
            ],
        )
        degraded = True
        if fb is not None:
            provider, model, pool_used, posture_used, options = fb
            note = f"antigravity:gemini is RED -> fallback to {provider}/{model} ({pool_used}={posture_used})"
        else:
            provider = cf_e["providerInstanceId"]
            model = cf_e["model"]
            pool_used = "claudeAgent:core"
            posture_used = pools[pool_used]
            options = _filter_options(cf_e, {"effort": "medium"})
            note = f"All fallback pools are RED; defaulting degraded slot to {provider}/{model}"
        warnings.append(f"{slot_id}: {note}")
    elif posture in ("YELLOW", "ORANGE"):
        provider = gm_e["providerInstanceId"]
        model = gm_e["model"]
        options = _filter_options(gm_e, {"thought_level": "medium"})
        note = f"antigravity:gemini is {posture} -> stepped down thought_level to medium"
        warnings.append(f"{slot_id}: {note}")
    else:
        provider = gm_e["providerInstanceId"]
        model = gm_e["model"]
        options = _filter_options(gm_e, {"thought_level": "high"})

    chosen_entry = next((e for e in (gm_e, cf_e, cs_e, pt_e) if e["model"] == model and e["providerInstanceId"] == provider), None)
    slot: dict[str, Any] = {
        "slot_id": slot_id,
        "family": _entry_family(chosen_entry, model),
        "requested_family": "gemini",
        "providerInstanceId": provider,
        "model": model,
        "options": options,
        "pool": pool_used,
        "posture": posture_used,
        "degraded": degraded,
        "note": note,
    }
    if lens is not None:
        slot["lens"] = lens
    return slot


def _claude_slot(
    slot_id: str,
    pools: dict[str, str],
    warnings: list[str],
    *,
    models: dict[str, dict[str, Any]],
    prefer_fable: bool = False,
    judge_effort: str | None = None,
    lens: str | None = None,
) -> dict[str, Any]:
    core_posture = pools["claudeAgent:core"]
    fable_posture = pools["claudeAgent:fable"]
    degraded = False
    pool_used = "claudeAgent:core"
    posture_used = core_posture
    cl_hero = models["claude_hero"]
    cl_std = models["claude_standard"]
    pt_e = models["partner_claude"]
    gm_e = models["gemini_standard"]
    cs_e = models["codex_standard"]

    if core_posture in ("ORANGE", "RED"):
        fb = _pick_healthy_fallback(
            pools,
            [
                (pt_e["providerInstanceId"], pt_e["model"], "antigravity:partner_claude", _filter_options(pt_e, {"thought_level": "medium"}), _filter_options(pt_e, {"thought_level": "low"})),
                (gm_e["providerInstanceId"], gm_e["model"], "antigravity:gemini", _filter_options(gm_e, {"thought_level": "high"}), _filter_options(gm_e, {"thought_level": "medium"})),
                (cs_e["providerInstanceId"], cs_e["model"], "codex", _filter_options(cs_e, {"reasoningEffort": "high"}), _filter_options(cs_e, {"reasoningEffort": "medium"})),
            ],
        )
        if fb is not None:
            provider, model, pool_used, posture_used, options = fb
            chosen_fb = next((e for e in (pt_e, gm_e, cs_e) if e["model"] == model and e["providerInstanceId"] == provider), None)
            degraded = _entry_family(chosen_fb, model) != "claude"
            note = f"claudeAgent:core is {core_posture} -> overflow to {provider}/{model} ({pool_used}={posture_used})"
        else:
            provider = gm_e["providerInstanceId"]
            model = gm_e["model"]
            options = _filter_options(gm_e, {"thought_level": "medium"})
            pool_used = "antigravity:gemini"
            posture_used = pools[pool_used]
            degraded = True
            note = f"claudeAgent:core and all fallback pools are RED; defaulting to {provider}/{model}"
        warnings.append(f"{slot_id}: {note}")
    elif prefer_fable and fable_posture == "GREEN":
        provider = cl_hero["providerInstanceId"]
        model = cl_hero["model"]
        options = _filter_options(cl_hero, {"effort": "high", "fastMode": False})
        pool_used = "claudeAgent:fable"
        posture_used = fable_posture
        note = f"claudeAgent:fable is GREEN -> selected {model}"
    else:
        provider = cl_std["providerInstanceId"]
        model = cl_std["model"]
        base_effort = judge_effort or "medium"
        if core_posture == "YELLOW":
            effort = "medium" if base_effort == "high" else "low"
            note = f"claudeAgent:core is YELLOW -> stepped effort {base_effort} -> {effort}"
            warnings.append(f"{slot_id}: {note}")
        else:
            effort = base_effort
            if prefer_fable and fable_posture != "GREEN":
                note = f"claudeAgent:fable is {fable_posture} -> using {model}"
                warnings.append(f"{slot_id}: {note}")
            else:
                note = f"claudeAgent:core is {core_posture}"
        options = _filter_options(cl_std, {"effort": effort, "fastMode": False})

    chosen_entry = next((e for e in (cl_hero, cl_std, pt_e, gm_e, cs_e) if e["model"] == model and e["providerInstanceId"] == provider), None)
    slot: dict[str, Any] = {
        "slot_id": slot_id,
        "family": _entry_family(chosen_entry, model),
        "requested_family": "claude",
        "providerInstanceId": provider,
        "model": model,
        "options": options,
        "pool": pool_used,
        "posture": posture_used,
        "degraded": degraded,
        "note": note,
    }
    if lens is not None:
        slot["lens"] = lens
    return slot


def _codex_slot(
    slot_id: str,
    pools: dict[str, str],
    warnings: list[str],
    *,
    models: dict[str, dict[str, Any]],
    allow_astra: bool = False,
    active_astra: int = 0,
    astra_taken: bool = False,
    lens: str | None = None,
) -> tuple[dict[str, Any], bool]:
    posture = pools["codex"]
    degraded = False
    used_astra = False
    pool_used = "codex"
    posture_used = posture
    gm_e = models["gemini_standard"]
    cf_e = models["claude_fast"]
    pt_e = models["partner_claude"]
    cx_hero = models["codex_hero"]
    cx_std = models["codex_standard"]

    if posture in ("ORANGE", "RED"):
        fb = _pick_healthy_fallback(
            pools,
            [
                (gm_e["providerInstanceId"], gm_e["model"], "antigravity:gemini", _filter_options(gm_e, {"thought_level": "high"}), _filter_options(gm_e, {"thought_level": "medium"})),
                (cf_e["providerInstanceId"], cf_e["model"], "claudeAgent:core", _filter_options(cf_e, {"effort": "high"}), _filter_options(cf_e, {"effort": "medium"})),
                (pt_e["providerInstanceId"], pt_e["model"], "antigravity:partner_claude", _filter_options(pt_e, {"thought_level": "medium"}), _filter_options(pt_e, {"thought_level": "low"})),
            ],
        )
        degraded = True
        if fb is not None:
            provider, model, pool_used, posture_used, options = fb
            note = f"codex is {posture} -> fallback to {provider}/{model} ({pool_used}={posture_used})"
        else:
            provider = gm_e["providerInstanceId"]
            model = gm_e["model"]
            options = _filter_options(gm_e, {"thought_level": "medium"})
            pool_used = "antigravity:gemini"
            posture_used = pools[pool_used]
            note = f"codex and all fallback pools are RED; defaulting to {provider}/{model}"
        warnings.append(f"{slot_id}: {note}")
    elif allow_astra and posture == "GREEN" and active_astra < 1 and not astra_taken:
        provider = cx_hero["providerInstanceId"]
        model = cx_hero["model"]
        options = _filter_options(cx_hero, {"reasoningEffort": "high"})
        used_astra = True
        note = f"codex is GREEN and active astra count < 1 -> selected {model}"
    else:
        provider = cx_std["providerInstanceId"]
        model = cx_std["model"]
        if posture == "YELLOW":
            options = _filter_options(cx_std, {"reasoningEffort": "medium"})
            note = "codex is YELLOW -> stepped down reasoningEffort to medium"
            warnings.append(f"{slot_id}: {note}")
        elif allow_astra and (active_astra >= 1 or astra_taken):
            options = _filter_options(cx_std, {"reasoningEffort": "high"})
            note = f"{cx_hero['model']} concurrency cap reached (max 1) -> using {model}"
            warnings.append(f"{slot_id}: {note}")
        else:
            options = _filter_options(cx_std, {"reasoningEffort": "high"})
            note = f"codex is {posture}"

    chosen_entry = next((e for e in (cx_hero, cx_std, gm_e, cf_e, pt_e) if e["model"] == model and e["providerInstanceId"] == provider), None)
    slot: dict[str, Any] = {
        "slot_id": slot_id,
        "family": _entry_family(chosen_entry, model),
        "requested_family": "codex",
        "providerInstanceId": provider,
        "model": model,
        "options": options,
        "pool": pool_used,
        "posture": posture_used,
        "degraded": degraded,
        "note": note,
    }
    if lens is not None:
        slot["lens"] = lens
    return slot, used_astra


def _build_family_slot(
    family: str,
    slot_id: str,
    pools: dict[str, str],
    warnings: list[str],
    *,
    models: dict[str, dict[str, Any]],
    prefer_fable: bool,
    allow_astra: bool,
    active_astra: int,
    astra_taken: bool,
    lens: str | None = None,
) -> tuple[dict[str, Any], bool]:
    if family == "gemini":
        return _gemini_slot(slot_id, pools, warnings, models=models, lens=lens), False
    if family == "claude":
        return (
            _claude_slot(
                slot_id,
                pools,
                warnings,
                models=models,
                prefer_fable=prefer_fable,
                lens=lens,
            ),
            False,
        )
    if family == "codex":
        return _codex_slot(
            slot_id,
            pools,
            warnings,
            models=models,
            allow_astra=allow_astra,
            active_astra=active_astra,
            astra_taken=astra_taken,
            lens=lens,
        )
    raise ValueError(f"Unknown family: {family}")


def build_roster(
    mode: str = "standard",
    domain: str = "technical",
    hero: bool = False,
    self_judge: bool = False,
    candidates: int = 6,
    snapshot: dict[str, Any] | None = None,
    judge_family: str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build Stage 1, Stage 2, and Stage 3 model rosters honoring t3-usage or config."""
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")
    if domain not in VALID_DOMAINS:
        raise ValueError(f"Invalid domain {domain!r}; expected one of {VALID_DOMAINS}")
    if judge_family is not None and judge_family not in ("gemini", "claude", "codex"):
        raise ValueError(f"Invalid judge_family {judge_family!r}; expected gemini, claude, or codex")
    if mode == "wide" and not (WIDE_MIN_CANDIDATES <= candidates <= WIDE_MAX_CANDIDATES):
        raise ValueError(
            f"--candidates for --wide must be between {WIDE_MIN_CANDIDATES} and "
            f"{WIDE_MAX_CANDIDATES}, got {candidates}"
        )

    pools, active_astra, warnings = _extract_pools(snapshot, config=config)
    models = _apply_config_models(_resolve_models(snapshot), config)
    prefer_fable = hero or (domain == "creative")

    stage1: list[dict[str, Any]] = []
    stage2: list[dict[str, Any]] = []
    stage1_astra_taken = False

    if mode == "standard":
        for slot_id, family in (
            ("r1_gemini", "gemini"),
            ("r2_claude", "claude"),
            ("r3_codex", "codex"),
        ):
            slot, used_astra = _build_family_slot(
                family,
                slot_id,
                pools,
                warnings,
                models=models,
                prefer_fable=prefer_fable,
                allow_astra=hero,
                active_astra=active_astra,
                astra_taken=stage1_astra_taken,
            )
            stage1.append(slot)
            stage1_astra_taken = stage1_astra_taken or used_astra

        for rt_id, family in (
            ("rt_gemini", "gemini"),
            ("rt_claude", "claude"),
            ("rt_codex", "codex"),
        ):
            rt_slot, _ = _build_family_slot(
                family,
                rt_id,
                pools,
                warnings,
                models=models,
                prefer_fable=False,
                allow_astra=False,
                active_astra=active_astra,
                astra_taken=True,
            )
            stage2.append(rt_slot)

    elif mode == "fast":
        alt_family = "claude" if domain == "creative" else "codex"
        fast_pairs = [
            ("r1_gemini", "gemini"),
            (f"r2_{alt_family}", alt_family),
        ]
        for slot_id, family in fast_pairs:
            slot, used_astra = _build_family_slot(
                family,
                slot_id,
                pools,
                warnings,
                models=models,
                prefer_fable=prefer_fable,
                allow_astra=hero,
                active_astra=active_astra,
                astra_taken=stage1_astra_taken,
            )
            stage1.append(slot)
            stage1_astra_taken = stage1_astra_taken or used_astra

        for rt_id, family in (
            ("rt_gemini", "gemini"),
            (f"rt_{alt_family}", alt_family),
        ):
            rt_slot, _ = _build_family_slot(
                family,
                rt_id,
                pools,
                warnings,
                models=models,
                prefer_fable=False,
                allow_astra=False,
                active_astra=active_astra,
                astra_taken=True,
            )
            stage2.append(rt_slot)

    else:  # wide
        families = ("gemini", "claude", "codex")
        for idx in range(candidates):
            family = families[idx % len(families)]
            lens = ORTHOGONAL_LENSES[idx % len(ORTHOGONAL_LENSES)]
            slot_id = f"c{idx + 1}"
            slot, used_astra = _build_family_slot(
                family,
                slot_id,
                pools,
                warnings,
                models=models,
                prefer_fable=prefer_fable,
                allow_astra=hero,
                active_astra=active_astra,
                astra_taken=stage1_astra_taken,
                lens=lens,
            )
            stage1.append(slot)
            stage1_astra_taken = stage1_astra_taken or used_astra

        # Non-Astra match judge pool cycling across all 3 families.
        for j_id, family in (
            ("mj_gemini", "gemini"),
            ("mj_claude", "claude"),
            ("mj_codex", "codex"),
        ):
            j_slot, _ = _build_family_slot(
                family,
                j_id,
                pools,
                warnings,
                models=models,
                prefer_fable=False,
                allow_astra=False,
                active_astra=active_astra,
                astra_taken=True,
            )
            stage2.append(j_slot)

    # Assign distinct orthogonal lenses if fallbacks collapsed >=2 Stage-1 slots onto one realized family.
    if mode in ("standard", "fast"):
        fam_counts: dict[str, int] = {}
        for slot in stage1:
            fam = slot["family"]
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
        lens_idx = 0
        for slot in stage1:
            if fam_counts[slot["family"]] >= 2 and slot.get("lens") is None:
                slot["lens"] = ORTHOGONAL_LENSES[lens_idx % len(ORTHOGONAL_LENSES)]
                lens_idx += 1

    target_judge_family = judge_family or (
        "claude" if domain == "creative" else ("gemini" if domain == "research" else "codex")
    )
    if self_judge:
        stage3_judge: dict[str, Any] = {
            "slot_id": "judge",
            "self_judge": True,
            "family": "coordinator",
            "requested_family": "coordinator",
            "providerInstanceId": "coordinator",
            "model": "current-session",
            "options": {},
            "pool": "coordinator",
            "posture": "GREEN",
            "degraded": False,
            "note": "Coordinator acts as Stage-3 Trajectory Judge (--self-judge).",
        }
    elif target_judge_family == "claude":
        stage3_judge = _claude_slot(
            "judge",
            pools,
            warnings,
            models=models,
            prefer_fable=hero,
            judge_effort="high",
        )
        stage3_judge["self_judge"] = False
    elif target_judge_family == "gemini":
        stage3_judge = _gemini_slot("judge", pools, warnings, models=models)
        stage3_judge["self_judge"] = False
    else:  # codex
        stage3_judge, _ = _codex_slot(
            "judge",
            pools,
            warnings,
            models=models,
            allow_astra=hero,
            active_astra=active_astra,
            astra_taken=False,
        )
        stage3_judge["self_judge"] = False

    roster_out: dict[str, Any] = {
        "mode": mode,
        "domain": domain,
        "hero": hero,
        "self_judge": self_judge,
        "candidates": len(stage1),
        "pools": pools,
        "active_astra": active_astra,
        "warnings": warnings,
        "stage1": stage1,
        "stage2": stage2,
        "stage3_judge": stage3_judge,
    }
    if isinstance(config, dict) and isinstance(config.get("research_command"), str) and config["research_command"].strip():
        roster_out["research_command"] = config["research_command"].strip()
    return roster_out
