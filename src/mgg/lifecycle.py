"""Model lifecycle state machine.

    draft -> evaluating -> pending_approval -> approved -> production -> deprecated
                       \\-> rejected        \\-> rejected            \\-> rolled_back

A deprecated version can return to production only through a rollback.
Rejected and rolled_back are terminal: a fix is a new, separately evaluated version.
"""

from __future__ import annotations

from enum import StrEnum

from mgg.errors import IllegalTransitionError


class State(StrEnum):
    DRAFT = "draft"
    EVALUATING = "evaluating"
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    PRODUCTION = "production"
    DEPRECATED = "deprecated"
    ROLLED_BACK = "rolled_back"
    REJECTED = "rejected"


TRANSITIONS: dict[State, frozenset[State]] = {
    State.DRAFT: frozenset({State.EVALUATING}),
    State.EVALUATING: frozenset({State.PENDING_APPROVAL, State.REJECTED}),
    State.PENDING_APPROVAL: frozenset({State.APPROVED, State.REJECTED}),
    State.APPROVED: frozenset({State.PRODUCTION}),
    State.PRODUCTION: frozenset({State.DEPRECATED, State.ROLLED_BACK}),
    State.DEPRECATED: frozenset({State.PRODUCTION}),
    State.ROLLED_BACK: frozenset(),
    State.REJECTED: frozenset(),
}

TERMINAL_STATES = frozenset(s for s, targets in TRANSITIONS.items() if not targets)


def can_transition(current: State | str, target: State | str) -> bool:
    return State(target) in TRANSITIONS[State(current)]


def check_transition(current: State | str, target: State | str) -> None:
    if not can_transition(current, target):
        allowed = ", ".join(sorted(TRANSITIONS[State(current)])) or "none (terminal state)"
        raise IllegalTransitionError(
            f"illegal transition {State(current)} -> {State(target)}; allowed: {allowed}"
        )
