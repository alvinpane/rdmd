"""
RDMD State Operations — entity map updates, dedup, normalization, state rendering.

Implements the update_entity_map contract from the design plan:
  - Deterministic confidence: min(0.95, 0.5 + 0.15 * evidence_count)
  - Contradictory evidence: max(0.2, confidence - conflict_penalty)
  - Cross-references via `related`
  - Dedup: normalized key → alias merge → evidence-overlap merge
"""

from __future__ import annotations

import re
import json
from typing import Any, Dict, List, Optional

from state_model import Entity, Evidence, ConflictMarker, RunState


# ---------------------------------------------------------------------------
# Name normalization
# ---------------------------------------------------------------------------

def normalize_name(name: Any) -> str:
    """Canonicalize an entity name to a stable key.

    Lowercased, whitespace-collapsed, non-alphanum stripped, underscored.
    """
    if name is None:
        return ""
    # If the model accidentally passes a dict/object, try common fields.
    if isinstance(name, dict):
        for k in ("name", "id", "title", "value", "entity"):
            v = name.get(k)
            if isinstance(v, str) and v.strip():
                name = v
                break
        else:
            return ""
    if not isinstance(name, str):
        return ""

    key = name.lower().strip()
    key = re.sub(r"[^a-z0-9\s]", "", key)
    key = re.sub(r"\s+", "_", key).strip("_")
    return key


# ---------------------------------------------------------------------------
# Entity map updates
# ---------------------------------------------------------------------------

def update_entity_map(
    state: RunState,
    findings: List[Dict[str, Any]],
    session_id: str,
    event_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Merge LLM extraction findings into the entity map.

    Each finding dict should have:
        name: str          — entity name
        type: str          — entity type (activity, person, place, ...)
        quote: str         — supporting quote
        line: int|None     — line number in session
        polarity: str      — "supports" (default) or "contradicts"
        related: list[str] — names of related entities

    Returns a state delta dict for tracing.
    """
    delta = {
        "created": [],
        "updated": [],
        "conflicts_added": [],
        "cross_refs_added": [],
    }

    for finding in findings:
        name = finding.get("name", "").strip()
        if not name:
            continue
        key = normalize_name(name)
        if not key:
            continue

        entity_type = finding.get("type", "unknown")
        quote = finding.get("quote", "")
        line = finding.get("line")
        polarity = finding.get("polarity", "supports")
        related_names = finding.get("related", [])
        if related_names is None:
            related_names = []
        # Be defensive: ensure related_names is iterable list-like.
        if isinstance(related_names, dict):
            related_names = [related_names]
        if isinstance(related_names, str):
            related_names = [related_names]
        if not isinstance(related_names, list):
            related_names = []

        evidence = Evidence(
            session_id=session_id,
            quote=quote,
            line=line,
            event_id=event_id,
            polarity=polarity,
        )

        if key not in state.entity_map:
            # New entity
            entity = Entity(
                name=name,
                entity_type=entity_type,
                confidence=0.5,
                evidence=[evidence],
            )
            entity.recompute_confidence()
            state.entity_map[key] = entity
            delta["created"].append(key)
        else:
            entity = state.entity_map[key]
            entity.evidence.append(evidence)

            # Detect contradiction: new evidence contradicts existing polarity
            if polarity == "contradicts":
                supporting = [e for e in entity.evidence if e.polarity == "supports"]
                if supporting:
                    marker = ConflictMarker(
                        evidence_for=supporting[-1],
                        evidence_against=evidence,
                    )
                    entity.conflict_markers.append(marker)
                    delta["conflicts_added"].append(key)

            entity.recompute_confidence()
            delta["updated"].append(key)

        # Cross-references
        entity = state.entity_map[key]
        for related_name in related_names:
            related_key = normalize_name(related_name)
            if related_key and related_key != key and related_key not in entity.related:
                entity.related.append(related_key)
                delta["cross_refs_added"].append(f"{key}->{related_key}")
                # Bidirectional: if the related entity exists, link back
                if related_key in state.entity_map:
                    other = state.entity_map[related_key]
                    if key not in other.related:
                        other.related.append(key)

    return delta


# ---------------------------------------------------------------------------
# Dedup
# ---------------------------------------------------------------------------

def merge_entities(state: RunState, source_key: str, target_key: str) -> bool:
    """Merge source entity into target. Returns True if merge happened."""
    if source_key not in state.entity_map or target_key not in state.entity_map:
        return False
    if source_key == target_key:
        return False

    source = state.entity_map[source_key]
    target = state.entity_map[target_key]

    # Move evidence
    target.evidence.extend(source.evidence)
    target.conflict_markers.extend(source.conflict_markers)

    # Merge aliases
    if source.name not in target.aliases:
        target.aliases.append(source.name)
    for alias in source.aliases:
        if alias not in target.aliases:
            target.aliases.append(alias)

    # Merge related (excluding self-refs)
    for rel in source.related:
        if rel != target_key and rel not in target.related:
            target.related.append(rel)

    # Recompute confidence on merged evidence
    target.recompute_confidence()

    # Mark source as merged
    source.status = "merged"
    source.merged_into = target_key

    return True


def find_dedup_candidates(state: RunState) -> List[tuple]:
    """Find entity pairs that may be duplicates.

    Returns list of (source_key, target_key, reason) tuples.
    """
    candidates = []
    active = {k: e for k, e in state.entity_map.items() if e.status == "active"}
    keys = list(active.keys())

    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1:]:
            e1 = active[k1]
            e2 = active[k2]

            # Alias overlap
            names1 = {normalize_name(n) for n in [e1.name] + e1.aliases}
            names2 = {normalize_name(n) for n in [e2.name] + e2.aliases}
            if names1 & names2:
                candidates.append((k1, k2, "alias_overlap"))
                continue

            # Evidence session overlap (>50% shared sessions)
            sessions1 = {ev.session_id for ev in e1.evidence}
            sessions2 = {ev.session_id for ev in e2.evidence}
            if sessions1 and sessions2:
                overlap = len(sessions1 & sessions2) / min(len(sessions1), len(sessions2))
                if overlap > 0.5 and e1.entity_type == e2.entity_type:
                    candidates.append((k1, k2, "evidence_overlap"))

    return candidates


# ---------------------------------------------------------------------------
# State summary rendering (for orchestrator consumption)
# ---------------------------------------------------------------------------

def render_state_summary(state: RunState) -> str:
    """Render compact state summary for orchestrator prompt."""
    lines = []
    lines.append(f"## Run State (cycle {state.cycle}, {state.current_phase})")
    lines.append(f"Query: {state.query}")
    # Survival signal (engine-enforced). Keep compact and legible.
    if getattr(state, "life_credits", None) is not None:
        credits = int(state.life_credits)
        spent = int(getattr(state, "life_spent", 0))
        earned = int(getattr(state, "life_earned", 0))
        last_cycle_cost = int(getattr(state, "life_last_cycle_cost", 0))

        # Projected runway (cycles remaining at last cycle's burn rate).
        if last_cycle_cost > 0:
            runway = credits / last_cycle_cost
            runway_str = f"~{runway:.1f} cycles remaining at last burn rate"
        elif state.cycle <= 1:
            runway_str = "first cycle (no burn rate yet)"
        else:
            runway_str = "unknown (no spend last cycle)"

        lines.append(
            f"Life credits: {credits} (spent={spent}, earned={earned})"
        )
        lines.append(
            f"Last cycle cost: {last_cycle_cost} credits | Projected runway: {runway_str}"
        )

        last_events = getattr(state, "life_last_events", None) or []
        if last_events:
            preview = last_events[-4:]
            lines.append("Recent life events:")
            for ev in preview:
                kind = (ev.get("kind") or "").strip() or "event"
                amt = ev.get("amount")
                reason = (ev.get("reason") or "").strip()
                if reason:
                    reason = reason[:140] + ("..." if len(reason) > 140 else "")
                lines.append(f"  - {kind} {amt}: {reason}")
    lines.append(f"Coverage: {state.coverage:.1%} ({len(state.searched_sessions)}/{state.total_sessions} sessions searched)")
    lines.append(f"Search terms used: {', '.join(state.search_terms_used[:20])}")
    lines.append("")

    # Persistent reasoning memory (DMD-style scratchpad reasoning).
    # Keep this compact to avoid runaway prompt growth.
    if getattr(state, "reasoning_notes", None):
        notes = state.reasoning_notes[-4:]  # most recent notes only
        lines.append("### Reasoning Memory (most recent first)")
        for n in reversed(notes):
            intent = (n.intent or "").strip()
            intent = intent[:140] + ("..." if len(intent) > 140 else "")
            txt = (n.text or "").strip().replace("\n", " ")
            txt = txt[:260] + ("..." if len(txt) > 260 else "")
            lines.append(f"  - ({n.phase}, cycle {n.cycle}) intent={intent!r} reasoning={txt!r}")
        lines.append("")

    # Entity summary
    active = [e for e in state.entity_map.values() if e.status == "active"]
    if active:
        lines.append(f"### Entities ({len(active)} active)")
        confirmed = [e for e in active if e.confidence >= 0.7]
        uncertain = [e for e in active if e.confidence < 0.7]

        if confirmed:
            lines.append(f"\nConfirmed ({len(confirmed)}):")
            for e in confirmed:
                lines.append(f"  - {e.summary_line()}")

        if uncertain:
            lines.append(f"\nUncertain ({len(uncertain)}):")
            for e in uncertain:
                lines.append(f"  - {e.summary_line()}")
    else:
        lines.append("### Entities: none found yet")

    # Conflicts
    conflicted = state.conflicted_entities
    if conflicted:
        lines.append(f"\n### Conflicts ({len(conflicted)})")
        for key in conflicted:
            entity = state.entity_map[key]
            lines.append(f"  - {entity.name}: {entity.contradicting_count} contradictions")

    lines.append(f"\n### Phase history: {' → '.join(state.phase_history[-10:])}")
    lines.append(f"Elapsed: {state.elapsed_ms}ms")

    return "\n".join(lines)
