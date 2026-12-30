"""
app/core/key_alert_dispatcher.py
Phase 72: Compliance Key Alert Dispatcher & Webhook Notifications.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

VALID_ALERT_EVENTS: frozenset[str] = frozenset({"grace_window", "rotated", "expired"})


@dataclass
class WebhookSubscription:
    webhook_id: str
    url: str
    events: tuple[str, ...]
    enabled: bool = True
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "webhook_id": self.webhook_id,
            "url": self.url,
            "events": list(self.events),
            "enabled": self.enabled,
            "created_at": self.created_at,
        }


class KeyAlertDispatcher:
    """Thread-safe alert dispatcher for compliance key lifecycle webhook notifications."""

    def __init__(self, cooldown_seconds: float = 60.0) -> None:
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._lock = threading.RLock()
        self._webhooks: dict[str, WebhookSubscription] = {}
        self._last_sent: dict[tuple[str, str, str], float] = {}
        self._history: list[dict[str, Any]] = []
        self._total_dispatched = 0
        self._total_deduplicated = 0

    def register_webhook(
        self,
        url: str,
        events: list[str] | None = None,
        webhook_id: str | None = None,
    ) -> dict[str, Any]:
        clean_url = url.strip()
        if not clean_url or not clean_url.startswith(("http://", "https://")):
            raise ValueError("url must be a valid http:// or https:// endpoint")

        requested = events if events is not None else sorted(VALID_ALERT_EVENTS)
        normalized = tuple(sorted({str(e).strip().lower() for e in requested}))
        if not normalized or not set(normalized).issubset(VALID_ALERT_EVENTS):
            raise ValueError(
                f"events must be a non-empty subset of {sorted(VALID_ALERT_EVENTS)}"
            )

        wid = (webhook_id or f"wh_{uuid.uuid4().hex[:8]}").strip()
        sub = WebhookSubscription(webhook_id=wid, url=clean_url, events=normalized)
        with self._lock:
            self._webhooks[wid] = sub
        return sub.to_dict()

    def dispatch_alert(
        self,
        key_id: str,
        event_type: str,
        severity: str = "warning",
        details: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        clean_key = key_id.strip()
        clean_event = event_type.strip().lower()
        if not clean_key:
            raise ValueError("key_id must not be empty")
        if clean_event not in VALID_ALERT_EVENTS:
            raise ValueError(f"event_type must be one of {sorted(VALID_ALERT_EVENTS)}")

        ts = time.time() if now is None else float(now)
        deliveries: list[dict[str, Any]] = []
        suppressed: list[str] = []

        with self._lock:
            for wid, sub in self._webhooks.items():
                if not sub.enabled or clean_event not in sub.events:
                    continue

                dedup_key = (wid, clean_key, clean_event)
                last_ts = self._last_sent.get(dedup_key)
                if last_ts is not None and (ts - last_ts) < self.cooldown_seconds:
                    self._total_deduplicated += 1
                    suppressed.append(wid)
                    continue

                self._last_sent[dedup_key] = ts
                self._total_dispatched += 1
                record = {
                    "delivery_id": f"alr_{uuid.uuid4().hex[:10]}",
                    "webhook_id": wid,
                    "url": sub.url,
                    "key_id": clean_key,
                    "event_type": clean_event,
                    "severity": severity,
                    "details": dict(details or {}),
                    "dispatched_at": ts,
                    "status": "delivered",
                }
                self._history.append(record)
                deliveries.append(record)

        return {
            "key_id": clean_key,
            "event_type": clean_event,
            "delivered_count": len(deliveries),
            "suppressed_count": len(suppressed),
            "suppressed_webhooks": suppressed,
            "deliveries": deliveries,
        }

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "registered_webhooks": len(self._webhooks),
                "total_dispatched": self._total_dispatched,
                "total_deduplicated": self._total_deduplicated,
                "cooldown_seconds": self.cooldown_seconds,
                "recent_deliveries": self._history[-10:],
            }
