"""Hash-chained audit trail.

Each entry stores the SHA-256 of its own canonical content plus the previous
entry's hash. Editing, deleting or reordering any entry breaks every hash after
it, which `verify` reports with the first offending sequence number.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from mgg.db import utcnow
from mgg.models import AuditEntry

GENESIS_HASH = "0" * 64


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def entry_hash(
    *,
    seq: int,
    ts: str,
    actor: str,
    action: str,
    entity_type: str,
    entity_id: str,
    payload: str,
    reason: str,
    prev_hash: str,
) -> str:
    body = canonical_json(
        {
            "seq": seq,
            "ts": ts,
            "actor": actor,
            "action": action,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "payload": payload,
            "reason": reason,
            "prev_hash": prev_hash,
        }
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    entries_checked: int
    first_bad_seq: int | None = None
    message: str = "audit chain intact"


class AuditLog:
    def __init__(self, session: Session) -> None:
        self.session = session

    def append(
        self,
        *,
        actor: str,
        action: str,
        entity_type: str,
        entity_id: str | int,
        payload: dict[str, Any] | None = None,
        reason: str = "",
    ) -> AuditEntry:
        last = self.session.scalars(
            select(AuditEntry).order_by(AuditEntry.seq.desc()).limit(1)
        ).first()
        seq = 1 if last is None else last.seq + 1
        prev_hash = GENESIS_HASH if last is None else last.hash
        fields = {
            "seq": seq,
            "ts": utcnow().isoformat(timespec="microseconds"),
            "actor": actor,
            "action": action,
            "entity_type": entity_type,
            "entity_id": str(entity_id),
            "payload": canonical_json(payload or {}),
            "reason": reason,
            "prev_hash": prev_hash,
        }
        entry = AuditEntry(**fields, hash=entry_hash(**fields))
        self.session.add(entry)
        self.session.flush()
        return entry

    def entries(
        self, entity_type: str | None = None, entity_id: str | None = None
    ) -> list[AuditEntry]:
        stmt = select(AuditEntry).order_by(AuditEntry.seq)
        if entity_type:
            stmt = stmt.where(AuditEntry.entity_type == entity_type)
        if entity_id:
            stmt = stmt.where(AuditEntry.entity_id == entity_id)
        return list(self.session.scalars(stmt))

    def verify(self) -> VerificationResult:
        prev_hash = GENESIS_HASH
        expected_seq = 1
        count = 0
        for entry in self.session.scalars(select(AuditEntry).order_by(AuditEntry.seq)):
            count += 1
            if entry.seq != expected_seq:
                return VerificationResult(
                    False,
                    count,
                    entry.seq,
                    f"sequence gap: expected {expected_seq}, got {entry.seq}",
                )
            if entry.prev_hash != prev_hash:
                return VerificationResult(
                    False, count, entry.seq, f"entry {entry.seq} does not link to its predecessor"
                )
            recomputed = entry_hash(
                seq=entry.seq,
                ts=entry.ts,
                actor=entry.actor,
                action=entry.action,
                entity_type=entry.entity_type,
                entity_id=entry.entity_id,
                payload=entry.payload,
                reason=entry.reason,
                prev_hash=entry.prev_hash,
            )
            if recomputed != entry.hash:
                return VerificationResult(
                    False, count, entry.seq, f"entry {entry.seq} content does not match its hash"
                )
            prev_hash = entry.hash
            expected_seq += 1
        return VerificationResult(True, count)
