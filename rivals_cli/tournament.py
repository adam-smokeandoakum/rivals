"""Pairwise 1v1 Elo tournament scheduling, verdict parsing, and updates."""

from __future__ import annotations

import json
import random
import re
from typing import Any

DEFAULT_RATING = 1500.0

_WINNER_RE = re.compile(
    r"^\s*(?:[-*]\s*)?\*{0,2}WINNER\*{0,2}\s*:\s*"
    r"(?:(?:Proposal|Candidate)\s+)?\*{0,2}([A-Z])\*{0,2}\b",
    re.IGNORECASE | re.MULTILINE,
)

_CONFIDENCE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?\*{0,2}CONFIDENCE\*{0,2}\s*:\s*\*{0,2}(\d{1,3})\*{0,2}\s*%?",
    re.IGNORECASE | re.MULTILINE,
)

_WORTH_PRESERVING_HEADING_RE = re.compile(
    r"^#{1,3}\s+Worth\s+Preserving(?:\s+From\s+Both)?\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_WORTH_PRESERVING_INLINE_RE = re.compile(
    r"^\s*\*{0,2}WORTH_PRESERVING\*{0,2}\s*:\s*(.*)$",
    re.IGNORECASE | re.MULTILINE,
)


def _canon_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _find_round2_edges(
    sorted_labels: list[str],
    previous_pairs: set[tuple[str, str]],
    target_degree: int = 2,
) -> list[tuple[str, str]]:
    """Find Swiss-ordered distinct new pairs up to target_degree per candidate."""
    n = len(sorted_labels)
    if n < 2:
        return []

    rank = {lbl: idx for idx, lbl in enumerate(sorted_labels)}
    # Candidate edges ordered by Swiss proximity (adjacent rating ranks first).
    candidate_edges: list[tuple[str, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            pair = _canon_pair(sorted_labels[i], sorted_labels[j])
            if pair not in previous_pairs:
                candidate_edges.append(pair)
    candidate_edges.sort(key=lambda e: (abs(rank[e[0]] - rank[e[1]]), rank[e[0]], rank[e[1]]))

    degrees = {lbl: 0 for lbl in sorted_labels}
    chosen: list[tuple[str, str]] = []

    def backtrack(idx: int) -> bool:
        if all(d == target_degree for d in degrees.values()):
            return True
        if idx >= len(candidate_edges):
            return False
        # Pruning: remaining edges cannot satisfy remaining total degree.
        needed = sum(target_degree - d for d in degrees.values())
        if (len(candidate_edges) - idx) * 2 < needed:
            return False
        u, v = candidate_edges[idx]
        if degrees[u] < target_degree and degrees[v] < target_degree:
            degrees[u] += 1
            degrees[v] += 1
            chosen.append((u, v))
            if backtrack(idx + 1):
                return True
            chosen.pop()
            degrees[u] -= 1
            degrees[v] -= 1
        return backtrack(idx + 1)

    if len(candidate_edges) >= (n * target_degree) // 2 and backtrack(0):
        return chosen

    # Fallback: greedy Swiss fill when an exact 2-regular complement doesn't exist.
    chosen.clear()
    degrees = {lbl: 0 for lbl in sorted_labels}
    for u, v in candidate_edges:
        if degrees[u] < target_degree and degrees[v] < target_degree:
            chosen.append((u, v))
            degrees[u] += 1
            degrees[v] += 1
    return chosen


def schedule_pairwise_round(
    labels: list[str],
    round_num: int,
    previous_pairs: set[tuple[str, str]],
    ratings: dict[str, float] | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Schedule 1v1 matches (K=2 distinct opponents per candidate, no rematches)."""
    if len(labels) < 3:
        raise ValueError(f"Pairwise K=2 tournament requires at least 3 labels, got {len(labels)}")

    rng = random.Random(seed) if seed is not None else random.SystemRandom()
    edges: list[tuple[str, str]] = []

    if round_num == 1:
        cycle = list(labels)
        rng.shuffle(cycle)
        for i in range(len(cycle)):
            u = cycle[i]
            v = cycle[(i + 1) % len(cycle)]
            pair = _canon_pair(u, v)
            if pair not in previous_pairs and pair not in edges:
                edges.append(pair)
    else:
        rating_map = ratings or {lbl: DEFAULT_RATING for lbl in labels}
        jitter = {lbl: rng.random() for lbl in labels}
        sorted_labels = sorted(
            labels,
            key=lambda lbl: (-float(rating_map.get(lbl, DEFAULT_RATING)), jitter[lbl], lbl),
        )
        edges = _find_round2_edges(sorted_labels, previous_pairs, target_degree=2)

    matches: list[dict[str, Any]] = []
    for idx, (u, v) in enumerate(edges, start=1):
        if rng.random() < 0.5:
            first, second = u, v
        else:
            first, second = v, u
        matches.append(
            {
                "match_id": f"r{round_num}_m{idx}",
                "round": round_num,
                "label_a": first,
                "label_b": second,
                "pair": list(_canon_pair(first, second)),
            }
        )
    return matches


def _extract_worth_preserving(text: str) -> str:
    heading_match = _WORTH_PRESERVING_HEADING_RE.search(text)
    if heading_match:
        rest = text[heading_match.end() :].lstrip("\r\n")
        next_heading = re.search(r"^#{1,3}\s+", rest, re.MULTILINE)
        section = rest[: next_heading.start()] if next_heading else rest
        return section.strip()

    inline_match = _WORTH_PRESERVING_INLINE_RE.search(text)
    if inline_match:
        return inline_match.group(1).strip()
    return ""


_FENCED_JSON_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.IGNORECASE | re.DOTALL)


def parse_match_verdict(text: str, valid_labels: tuple[str, str]) -> dict[str, Any]:
    """Parse WINNER, CONFIDENCE, and WORTH_PRESERVING from a match judge reply.

    Prefers a trailing fenced JSON verdict block when present; otherwise parses
    WINNER/CONFIDENCE strictly from the first 10 non-empty lines so quoted text
    buried in proposal excerpts cannot hijack the match result.
    """
    allowed = {lbl.upper() for lbl in valid_labels}
    winner: str | None = None
    confidence: int | None = None
    confidence_defaulted = False

    json_matches = _FENCED_JSON_RE.findall(text)
    if json_matches:
        try:
            obj = json.loads(json_matches[-1])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and obj.get("winner") is not None:
            cand = str(obj["winner"]).strip().upper()
            if cand.startswith("PROPOSAL "):
                cand = cand[len("PROPOSAL ") :].strip()
            if cand.startswith("CANDIDATE "):
                cand = cand[len("CANDIDATE ") :].strip()
            if cand not in allowed:
                raise ValueError(
                    f"Match verdict JSON winner {cand!r} is not in valid labels {sorted(allowed)}."
                )
            winner = cand
            if obj.get("confidence") is not None:
                confidence = max(0, min(100, int(obj["confidence"])))

    if winner is None:
        header_lines = [line for line in text.splitlines() if line.strip()][:10]
        header = "\n".join(header_lines)
        winner_match = _WINNER_RE.search(header)
        if not winner_match:
            raise ValueError(
                f"Match verdict missing required 'WINNER: <LABEL>' header in first 10 non-empty lines (valid: {sorted(allowed)})."
            )
        winner = winner_match.group(1).upper()
        if winner not in allowed:
            raise ValueError(
                f"Match verdict winner {winner!r} is not in valid labels {sorted(allowed)}."
            )
        conf_match = _CONFIDENCE_RE.search(header)
        if conf_match:
            confidence = max(0, min(100, int(conf_match.group(1))))

    if confidence is None:
        confidence = 70
        confidence_defaulted = True

    loser = next(lbl for lbl in valid_labels if lbl.upper() != winner).upper()
    worth_preserving = _extract_worth_preserving(text)
    return {
        "winner": winner,
        "loser": loser,
        "confidence": confidence,
        "confidence_defaulted": confidence_defaulted,
        "worth_preserving": worth_preserving,
    }


def update_elo(
    ratings: dict[str, float],
    matches: list[dict[str, Any]],
    k_base: float = 32.0,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Apply confidence-weighted Elo updates and return (updated_ratings, standings)."""
    updated = {lbl: float(score) for lbl, score in ratings.items()}
    wins = {lbl: 0 for lbl in updated}
    losses = {lbl: 0 for lbl in updated}

    for match in matches:
        winner = match["winner"]
        loser = match["loser"]
        confidence = max(0.0, min(100.0, float(match.get("confidence", 70.0))))
        r_w = updated.setdefault(winner, DEFAULT_RATING)
        r_l = updated.setdefault(loser, DEFAULT_RATING)
        wins.setdefault(winner, 0)
        losses.setdefault(loser, 0)
        wins.setdefault(loser, 0)
        losses.setdefault(winner, 0)

        expected_w = 1.0 / (1.0 + 10.0 ** ((r_l - r_w) / 400.0))
        k = k_base * (0.5 + 0.5 * (confidence / 100.0))
        delta = k * (1.0 - expected_w)
        updated[winner] = r_w + delta
        updated[loser] = r_l - delta
        wins[winner] += 1
        losses[loser] += 1

    standings = [
        {
            "label": lbl,
            "rating": round(score, 2),
            "wins": wins[lbl],
            "losses": losses[lbl],
            "matches": wins[lbl] + losses[lbl],
        }
        for lbl, score in updated.items()
    ]
    standings.sort(key=lambda row: (-row["rating"], -row["wins"], row["label"]))
    return {k: round(v, 4) for k, v in updated.items()}, standings


def should_early_stop(standings: list[dict[str, Any]], round_num: int) -> bool:
    """Stop after Round 2 (the >40 Elo Round-1 rule was unreachable dead code)."""
    return round_num >= 2
