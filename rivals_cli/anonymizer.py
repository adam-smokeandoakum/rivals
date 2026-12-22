"""Safe identity scrubbing and randomized blind labeling for rivals."""

from __future__ import annotations

import random
import re

_METADATA_HEADER_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*|#+\s*)?"
    r"(?:"
    r"Generated\s+by(?:\*\*)?\s*:\s*.*"
    r"|(?:Model|Provider|Author|Agent|Assistant)(?:\*\*)?\s*:\s*.*"
    r"(?:claude|gemini|codex|chatgpt|gpt-[\d.]|anthropic|openai|google\s+deepmind|antigravity|opus|sonnet|haiku|fable|astra|sol|luna|neon|helium|hydrogen|\b(?:r\d+|rt|mj)_(?:gemini|claude|codex)\b|\bai\s+(?:model|assistant)\b).*"
    r")$",
    re.IGNORECASE,
)

_SLOT_ID_RE = re.compile(r"\b(?:r\d+|rt|mj)_(?:gemini|claude|codex)\b", re.IGNORECASE)

_MODEL_OR_PROVIDER = (
    r"(?:claude(?:[\s-]+(?:opus|sonnet|haiku|fable)[\s\w.-]*)?"
    r"|gemini(?:[\s-]+[\d.]+(?:[\s-]+(?:neon|carbon|helium|hydrogen|pro|flash|ultra))?)?"
    r"|codex"
    r"|chatgpt"
    r"|gpt-[\d.]+(?:-[\w.-]+)?"
    r"|anthropic"
    r"|openai"
    r"|google\s+deepmind"
    r"|antigravity)"
)

_SELF_REF_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:speaking\s+as|as\s+(?:an?\s+)?(?:ai(?:\s+(?:assistant|model))?\s+"
        r"(?:created|built|developed|made|trained)\s+by\s+)?)"
        + _MODEL_OR_PROVIDER
        + r"(?:\s*\([^)]{0,40}\))?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi\s*(?:am|'m)\s+(?:an?\s+ai(?:\s+(?:assistant|model))?\s+"
        r"(?:created|built|developed|made|trained)\s+by\s+"
        + _MODEL_OR_PROVIDER
        + r"|"
        + _MODEL_OR_PROVIDER
        + r")(?:\s*\([^)]{0,40}\))?",
        re.IGNORECASE,
    ),
]

_SIGNOFF_RE = re.compile(
    r"^\s*(?:[—–-]+|~)?\s*(?:\*\*)?"
    + _MODEL_OR_PROVIDER
    + r"(?:\*\*)?\s*(?:\([^)]{0,40}\))?\s*\.?\s*$",
    re.IGNORECASE,
)


def scrub_identity(text: str) -> tuple[str, int]:
    """Remove metadata headers, sign-offs, and self-referential model claims.

    Neutral technical mentions of models/providers in body text (e.g., comparing
    Claude vs Gemini vs GPT-6 latency) are intentionally preserved.
    """
    lines = text.splitlines()
    scrub_count = 0
    non_empty_seen = 0
    kept_lines: list[str] = []

    # Strip metadata headers only within the first 12 non-empty lines.
    for line in lines:
        stripped = line.strip()
        if non_empty_seen < 12 and stripped:
            if _METADATA_HEADER_RE.match(line):
                scrub_count += 1
                non_empty_seen += 1
                continue
            non_empty_seen += 1
        kept_lines.append(line)

    # Strip trailing sign-off lines (check last 3 non-empty lines only).
    trailing_checked = 0
    for idx in range(len(kept_lines) - 1, -1, -1):
        if trailing_checked >= 3:
            break
        if not kept_lines[idx].strip():
            continue
        trailing_checked += 1
        if _SIGNOFF_RE.match(kept_lines[idx]):
            kept_lines.pop(idx)
            scrub_count += 1

    cleaned = "\n".join(kept_lines)

    for pattern in _SELF_REF_PATTERNS:
        cleaned, count = pattern.subn("[REDACTED]", cleaned)
        scrub_count += count

    cleaned, slot_hits = _SLOT_ID_RE.subn("[REDACTED_SLOT]", cleaned)
    scrub_count += slot_hits

    # Tidy any doubled leading blank lines produced by header stripping.
    cleaned = re.sub(r"^\n+", "", cleaned).rstrip() + "\n"
    return cleaned, scrub_count


def assign_labels(slot_ids: list[str], seed: int | None = None) -> list[tuple[str, str]]:
    """Fisher-Yates shuffle slot_ids and assign labels A, B, C, ..."""
    if len(slot_ids) > 26:
        raise ValueError(f"At most 26 labels supported, got {len(slot_ids)}")
    rng = random.Random(seed) if seed is not None else random.SystemRandom()
    shuffled = list(slot_ids)
    for i in range(len(shuffled) - 1, 0, -1):
        j = rng.randrange(i + 1)
        shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
    return [(chr(65 + idx), slot_id) for idx, slot_id in enumerate(shuffled)]


def per_reviewer_order(
    labels: list[str],
    reviewer_index: int,
    seed: int | None = None,
) -> list[str]:
    """Return a rotated presentation order per reviewer to avoid position bias."""
    if not labels:
        return []
    ordered = list(labels)
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(ordered)
    shift = reviewer_index % len(ordered)
    return ordered[shift:] + ordered[:shift]
