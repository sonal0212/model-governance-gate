import itertools

import pytest

from mgg.errors import IllegalTransitionError
from mgg.lifecycle import TERMINAL_STATES, TRANSITIONS, State, can_transition, check_transition

HAPPY_PATH = [
    State.DRAFT,
    State.EVALUATING,
    State.PENDING_APPROVAL,
    State.APPROVED,
    State.PRODUCTION,
    State.DEPRECATED,
]


def test_happy_path_is_legal() -> None:
    for current, target in itertools.pairwise(HAPPY_PATH):
        check_transition(current, target)


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (State.DRAFT, State.PRODUCTION),  # cannot skip evaluation and approval
        (State.DRAFT, State.APPROVED),
        (State.EVALUATING, State.APPROVED),  # cannot skip approval
        (State.EVALUATING, State.PRODUCTION),
        (State.PENDING_APPROVAL, State.PRODUCTION),
        (State.REJECTED, State.EVALUATING),  # rejected is terminal
        (State.ROLLED_BACK, State.PRODUCTION),  # rolled back is terminal
        (State.APPROVED, State.DRAFT),
    ],
)
def test_illegal_transitions_raise(current: State, target: State) -> None:
    assert not can_transition(current, target)
    with pytest.raises(IllegalTransitionError, match="illegal transition"):
        check_transition(current, target)


def test_every_state_has_a_rule() -> None:
    assert set(TRANSITIONS) == set(State)


def test_terminal_states() -> None:
    assert {State.REJECTED, State.ROLLED_BACK} == TERMINAL_STATES


def test_only_rollback_path_returns_to_production() -> None:
    into_production = {s for s, targets in TRANSITIONS.items() if State.PRODUCTION in targets}
    assert into_production == {State.APPROVED, State.DEPRECATED}


def test_accepts_plain_strings() -> None:
    check_transition("draft", "evaluating")
    with pytest.raises(IllegalTransitionError):
        check_transition("draft", "production")
