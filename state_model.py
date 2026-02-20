"""
RDMD State Model — Entity, Evidence, and RunState.

Persistent Python objects that replace DMD's prose scratchpad.
Confidence is deterministic, conflicts are explicit, cross-references are structural.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


@dataclass
class Evidence:
    """A single piece of evidence supporting or contradicting an entity."""

    session_id: str
    quote: str
    line: Optional[int] = None
    event_id: Optional[str] = None
    # Whether this evidence supports or contradicts the entity claim
    polarity: str = "supports"  # "supports" | "contradicts"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "quote": self.quote,
            "line": self.line,
            "event_id": self.event_id,
            "polarity": self.polarity,
        }


@dataclass
class ConflictMarker:
    """Explicit record of contradictory evidence for an entity."""

    evidence_for: Evidence
    evidence_against: Evidence
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_for": self.evidence_for.to_dict(),
            "evidence_against": self.evidence_against.to_dict(),
            "created_at": self.created_at,
        }


@dataclass
class Entity:
    """
    A discovered entity with deterministic confidence tracking.

    Confidence formula:
      - New entity (first evidence): 0.5
      - Consistent evidence: min(0.95, 0.5 + 0.15 * supporting_count)
      - Contradictory evidence: max(0.2, confidence - conflict_penalty)
    """

    name: str
    entity_type: str  # "activity", "person", "place", "item", etc.
    confidence: float = 0.5
    evidence: List[Evidence] = field(default_factory=list)
    related: List[str] = field(default_factory=list)  # normalized keys of related entities
    aliases: List[str] = field(default_factory=list)
    conflict_markers: List[ConflictMarker] = field(default_factory=list)
    status: str = "active"  # "active" | "merged" | "rejected"
    merged_into: Optional[str] = None  # normalized key if merged

    CONFLICT_PENALTY = 0.15

    @property
    def supporting_count(self) -> int:
        return sum(1 for e in self.evidence if e.polarity == "supports")

    @property
    def contradicting_count(self) -> int:
        return sum(1 for e in self.evidence if e.polarity == "contradicts")

    def recompute_confidence(self) -> float:
        """Deterministic confidence from evidence counts and conflicts."""
        sup = self.supporting_count
        con = self.contradicting_count
        if sup == 0 and con == 0:
            self.confidence = 0.5
        elif con == 0:
            self.confidence = min(0.95, 0.5 + 0.15 * sup)
        else:
            base = min(0.95, 0.5 + 0.15 * sup)
            penalty = self.CONFLICT_PENALTY * con
            self.confidence = max(0.2, base - penalty)
        return self.confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "entity_type": self.entity_type,
            "confidence": round(self.confidence, 3),
            "supporting_count": self.supporting_count,
            "contradicting_count": self.contradicting_count,
            "evidence": [e.to_dict() for e in self.evidence],
            "related": self.related,
            "aliases": self.aliases,
            "conflict_markers": [c.to_dict() for c in self.conflict_markers],
            "status": self.status,
            "merged_into": self.merged_into,
        }

    def summary_line(self) -> str:
        """One-line summary for state rendering."""
        sessions = sorted(set(e.session_id for e in self.evidence))
        conflicts = f" [{self.contradicting_count} conflicts]" if self.contradicting_count else ""
        return (
            f"{self.name} ({self.entity_type}) "
            f"conf={self.confidence:.2f} "
            f"evidence={self.supporting_count}{conflicts} "
            f"sessions=[{', '.join(sessions[:5])}{'...' if len(sessions) > 5 else ''}]"
        )

    @property
    def sessions(self) -> List[str]:
        """Convenience: sessions where this entity is mentioned (derived from evidence)."""
        return sorted(set(e.session_id for e in self.evidence))


@dataclass
class ReasoningNote:
    """
    Persistent orchestrator reasoning across cycles.

    This replaces the "accumulated reasoning" portion of DMD's scratchpad while keeping
    bookkeeping in structured Python objects.
    """

    cycle: int
    phase: str
    intent: str
    text: str
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cycle": self.cycle,
            "phase": self.phase,
            "intent": self.intent,
            "text": self.text,
            "created_at": self.created_at,
        }


@dataclass
class RunState:
    """
    Persistent state for a single RDMD query run.

    All fields survive across REPL execution turns.
    """

    run_id: str
    query: str
    entity_map: Dict[str, Entity] = field(default_factory=dict)
    searched_sessions: Set[str] = field(default_factory=set)
    total_sessions: int = 0
    search_terms_used: List[str] = field(default_factory=list)
    current_phase: str = "phase1"
    cycle: int = 0
    phase_history: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)
    # Orchestrator reasoning memory (DMD-style scratchpad reasoning, persisted)
    reasoning_notes: List[ReasoningNote] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Life credits (survival signal)
    # ------------------------------------------------------------------
    # Engine-enforced budget that is spent on actions and (optionally) earned back
    # only via verifiable progress. Models see a compact view in state summary.
    life_credits: int = 200
    life_spent: int = 0
    life_earned: int = 0
    # Append-only death records (e.g., credits exhausted, unsupported synthesis).
    life_deaths: List[Dict[str, Any]] = field(default_factory=list)
    # Compact recent spend/mint events for prompt context.
    life_last_events: List[Dict[str, Any]] = field(default_factory=list)
    # Per-cycle spend tracking (snapshot life_spent at cycle start).
    life_spent_at_cycle_start: int = 0
    life_last_cycle_cost: int = 0

    # ---- Derived metrics ----

    @property
    def coverage(self) -> float:
        if self.total_sessions == 0:
            return 0.0
        return len(self.searched_sessions) / self.total_sessions

    @property
    def uncertain_entities(self) -> List[str]:
        return [
            k for k, e in self.entity_map.items()
            if e.confidence < 0.7 and e.status == "active"
        ]

    @property
    def conflicted_entities(self) -> List[str]:
        return [
            k for k, e in self.entity_map.items()
            if e.contradicting_count > 0 and e.status == "active"
        ]

    @property
    def confirmed_entities(self) -> List[str]:
        return [
            k for k, e in self.entity_map.items()
            if e.confidence >= 0.7 and e.status == "active"
        ]

    @property
    def active_entity_count(self) -> int:
        return sum(1 for e in self.entity_map.values() if e.status == "active")

    @property
    def elapsed_ms(self) -> int:
        return int((time.time() - self.start_time) * 1000)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "query": self.query,
            "entity_map": {k: e.to_dict() for k, e in self.entity_map.items()},
            "searched_sessions": sorted(self.searched_sessions),
            "total_sessions": self.total_sessions,
            "search_terms_used": self.search_terms_used,
            "current_phase": self.current_phase,
            "cycle": self.cycle,
            "phase_history": self.phase_history,
            "errors": self.errors,
            "reasoning_notes": [n.to_dict() for n in self.reasoning_notes[-20:]],
            "life": {
                "credits": self.life_credits,
                "spent": self.life_spent,
                "earned": self.life_earned,
                "deaths": self.life_deaths[-10:],
                "last_events": self.life_last_events[-10:],
            },
            "coverage": round(self.coverage, 3),
            "uncertain_entities": self.uncertain_entities,
            "conflicted_entities": self.conflicted_entities,
            "confirmed_entities": self.confirmed_entities,
            "active_entity_count": self.active_entity_count,
            "elapsed_ms": self.elapsed_ms,
        }
