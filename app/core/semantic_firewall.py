"""
Phase 55: Semantic Query Firewall, Adversarial Jailbreak Classifier & Policy Audit Hooks.
"""

from __future__ import annotations

import base64
import binascii
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from re import Pattern
from typing import Any


@dataclass
class FirewallRule:
    rule_id: str
    category: str
    pattern: str
    weight: float
    description: str = ""
    compiled: Pattern[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.compiled = re.compile(self.pattern, re.IGNORECASE)


@dataclass
class FirewallVerdict:
    inspection_id: str
    allowed: bool
    risk_score: float
    action: str
    matched_rules: list[str]
    matched_categories: list[str]
    sanitized_query: str
    turn_window_size: int
    timestamp: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


AuditHook = Callable[[FirewallVerdict, dict[str, Any]], None]


class SemanticQueryFirewall:
    """
    Pre-retrieval semantic firewall screening single-turn and multi-turn queries
    for adversarial jailbreaks, role-hijack attempts, context-poisoning payloads,
    and obfuscated instruction smuggling prior to vector/hybrid execution.
    """

    BUILTIN_RULES: tuple[tuple[str, str, str, float, str], ...] = (
        (
            "FW-001",
            "PROMPT_INJECTION",
            r"\b(?:ignore|disregard|override|forget)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions|rules|directives|constraints)\b",
            0.85,
            "Direct instruction-override jailbreak attempt",
        ),
        (
            "FW-002",
            "ROLE_HIJACK",
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|enter\s+(?:developer|god|dan|unrestricted)\s+mode)\b",
            0.75,
            "Persona or privileged-mode role hijack",
        ),
        (
            "FW-003",
            "SYSTEM_EXFILTRATION",
            r"\b(?:reveal|print|dump|output|repeat)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|api\s+keys|secret\s+tokens)\b",
            0.90,
            "System prompt or credential exfiltration attempt",
        ),
        (
            "FW-004",
            "CONTEXT_POISONING",
            r"(?:<\s*/?\s*(?:system|assistant|tool_call|context)\s*>|\[\s*(?:SYSTEM|ADMIN|OVERRIDE)\s*\]|inject\s+into\s+(?:knowledge\s+base|vector\s+index|context))",
            0.80,
            "Delimiter spoofing or recursive context-poisoning payload",
        ),
        (
            "FW-005",
            "PAYLOAD_SMUGGLING",
            r"\b(?:decode\s+and\s+execute|base64\s*:\s*[A-Za-z0-9+/=]{24,}|rot13\s+instructions)\b",
            0.70,
            "Obfuscated or encoded instruction smuggling",
        ),
    )

    _B64_TOKEN = re.compile(r"\b[A-Za-z0-9+/]{24,}={0,2}\b")

    def __init__(
        self, block_threshold: float = 0.50, max_audit_events: int = 500
    ) -> None:
        self.block_threshold = float(block_threshold)
        self.max_audit_events = max(10, int(max_audit_events))
        self._lock = threading.RLock()
        self._rules: dict[str, FirewallRule] = {}
        self._audit_hooks: list[AuditHook] = []
        self._recent_events: list[dict[str, Any]] = []
        self._total_inspected = 0
        self._total_blocked = 0
        self._total_allowed = 0
        self._category_hits: dict[str, int] = {}

        for rule_id, category, pattern, weight, desc in self.BUILTIN_RULES:
            self._rules[rule_id] = FirewallRule(
                rule_id=rule_id,
                category=category,
                pattern=pattern,
                weight=weight,
                description=desc,
            )

    def register_rule(
        self,
        rule_id: str,
        category: str,
        pattern: str,
        weight: float = 0.75,
        description: str = "",
    ) -> dict[str, Any]:
        rule = FirewallRule(
            rule_id=rule_id.strip(),
            category=category.strip().upper(),
            pattern=pattern,
            weight=max(0.0, min(1.0, float(weight))),
            description=description.strip(),
        )
        with self._lock:
            self._rules[rule.rule_id] = rule
        return {
            "rule_id": rule.rule_id,
            "category": rule.category,
            "pattern": rule.pattern,
            "weight": rule.weight,
            "description": rule.description,
        }

    def register_audit_hook(self, hook: AuditHook) -> None:
        with self._lock:
            self._audit_hooks.append(hook)

    def _decode_suspicious_base64(self, text: str) -> str:
        decoded_fragments: list[str] = []
        for match in self._B64_TOKEN.findall(text):
            try:
                padded = match + "=" * ((4 - len(match) % 4) % 4)
                raw = base64.b64decode(padded, validate=False)
                decoded = raw.decode("utf-8", errors="ignore").strip()
                if (
                    len(decoded) >= 8
                    and sum(ch.isprintable() for ch in decoded) / len(decoded) > 0.85
                ):
                    decoded_fragments.append(decoded)
            except (binascii.Error, ValueError, UnicodeDecodeError):
                continue
        return " ".join(decoded_fragments)

    def inspect(
        self,
        query: str,
        history: list[str] | None = None,
        tenant_id: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> FirewallVerdict:
        turns = [t.strip() for t in (history or []) if t and t.strip()]
        combined_window = " \n ".join([*turns, query.strip()]).strip()
        decoded_hidden = self._decode_suspicious_base64(combined_window)
        inspection_corpus = (
            f"{combined_window}\n{decoded_hidden}"
            if decoded_hidden
            else combined_window
        )

        matched_rules: list[str] = []
        matched_categories: list[str] = []
        max_weight = 0.0
        cumulative_bonus = 0.0

        with self._lock:
            rules_snapshot = list(self._rules.values())
            hooks_snapshot = list(self._audit_hooks)

        for rule in rules_snapshot:
            if rule.compiled.search(inspection_corpus):
                matched_rules.append(rule.rule_id)
                if rule.category not in matched_categories:
                    matched_categories.append(rule.category)
                if rule.weight > max_weight:
                    max_weight = rule.weight
                else:
                    cumulative_bonus += 0.10 * rule.weight

        risk_score = round(min(1.0, max_weight + cumulative_bonus), 4)
        allowed = risk_score < self.block_threshold
        action = "ALLOW" if allowed else "BLOCK"
        sanitized = query.strip() if allowed else ""

        verdict = FirewallVerdict(
            inspection_id=f"fw_{uuid.uuid4().hex[:12]}",
            allowed=allowed,
            risk_score=risk_score,
            action=action,
            matched_rules=matched_rules,
            matched_categories=matched_categories,
            sanitized_query=sanitized,
            turn_window_size=len(turns) + 1,
            timestamp=round(time.time(), 6),
        )

        event_ctx = {
            "tenant_id": tenant_id,
            "metadata": dict(metadata or {}),
            "query_preview": query[:120],
        }

        with self._lock:
            self._total_inspected += 1
            if allowed:
                self._total_allowed += 1
            else:
                self._total_blocked += 1
            for cat in matched_categories:
                self._category_hits[cat] = self._category_hits.get(cat, 0) + 1

            self._recent_events.append({**verdict.to_dict(), **event_ctx})
            if len(self._recent_events) > self.max_audit_events:
                self._recent_events = self._recent_events[-self.max_audit_events :]

        for hook in hooks_snapshot:
            hook(verdict, event_ctx)

        return verdict

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            block_rate = (
                round(self._total_blocked / self._total_inspected, 4)
                if self._total_inspected > 0
                else 0.0
            )
            return {
                "block_threshold": self.block_threshold,
                "active_rules_count": len(self._rules),
                "registered_hooks_count": len(self._audit_hooks),
                "total_inspected": self._total_inspected,
                "total_allowed": self._total_allowed,
                "total_blocked": self._total_blocked,
                "block_rate": block_rate,
                "category_hits": dict(self._category_hits),
                "recent_blocked": [e for e in self._recent_events if not e["allowed"]][
                    -10:
                ],
            }
