import itertools

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError
from sqlalchemy.orm import Session

from mgg.audit import GENESIS_HASH, AuditLog, entry_hash


def _fill(session: Session, n: int = 5) -> AuditLog:
    log = AuditLog(session)
    for i in range(n):
        log.append(
            actor="alice",
            action="test.event",
            entity_type="thing",
            entity_id=i,
            payload={"i": i, "note": "synthetic"},
            reason=f"event {i}",
        )
    session.commit()
    return log


def _drop_triggers(session: Session) -> None:
    session.execute(text("DROP TRIGGER audit_log_no_update"))
    session.execute(text("DROP TRIGGER audit_log_no_delete"))


def test_chain_links_and_verifies(svc) -> None:
    log = _fill(svc.session)
    entries = log.entries()
    assert entries[0].prev_hash == GENESIS_HASH
    for prev, cur in itertools.pairwise(entries):
        assert cur.prev_hash == prev.hash
    result = log.verify()
    assert result.ok and result.entries_checked == 5


def test_database_rejects_update_and_delete(svc) -> None:
    _fill(svc.session)
    with pytest.raises(DatabaseError, match="append-only"):
        svc.session.execute(text("UPDATE audit_log SET actor = 'mallory' WHERE seq = 2"))
    svc.session.rollback()
    with pytest.raises(DatabaseError, match="append-only"):
        svc.session.execute(text("DELETE FROM audit_log WHERE seq = 2"))
    svc.session.rollback()


def test_detects_edited_entry(svc) -> None:
    log = _fill(svc.session)
    _drop_triggers(svc.session)
    svc.session.execute(text("UPDATE audit_log SET reason = 'nothing to see' WHERE seq = 3"))
    svc.session.commit()
    svc.session.expire_all()
    result = log.verify()
    assert not result.ok
    assert result.first_bad_seq == 3
    assert "does not match its hash" in result.message


def test_detects_edit_with_recomputed_hash(svc) -> None:
    """A forger who rewrites an entry and recomputes its hash still breaks the next link."""
    log = _fill(svc.session)
    _drop_triggers(svc.session)
    victim = log.entries()[1]
    forged_reason = "approved by the board"
    forged_hash = entry_hash(
        seq=victim.seq,
        ts=victim.ts,
        actor=victim.actor,
        action=victim.action,
        entity_type=victim.entity_type,
        entity_id=victim.entity_id,
        payload=victim.payload,
        reason=forged_reason,
        prev_hash=victim.prev_hash,
    )
    svc.session.execute(
        text("UPDATE audit_log SET reason = :r, hash = :h WHERE seq = :s"),
        {"r": forged_reason, "h": forged_hash, "s": victim.seq},
    )
    svc.session.commit()
    svc.session.expire_all()
    result = log.verify()
    assert not result.ok
    assert result.first_bad_seq == victim.seq + 1
    assert "does not link" in result.message


def test_detects_deleted_entry(svc) -> None:
    log = _fill(svc.session)
    _drop_triggers(svc.session)
    svc.session.execute(text("DELETE FROM audit_log WHERE seq = 4"))
    svc.session.commit()
    result = log.verify()
    assert not result.ok
    assert result.first_bad_seq == 5
    assert "sequence gap" in result.message


def test_empty_log_verifies(svc) -> None:
    assert AuditLog(svc.session).verify().ok
