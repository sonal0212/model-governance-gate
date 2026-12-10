import pytest

from mgg.evaluation import metrics as m

SCHEMA = {
    "type": "object",
    "required": ["ticker", "revenue_musd"],
    "additionalProperties": False,
    "properties": {
        "ticker": {"type": "string", "pattern": "^[A-Z]{2,5}$"},
        "revenue_musd": {"type": "number"},
    },
}


@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("Positive", "positive", 1.0),
        ("  the BBB+ ", "BBB+", 1.0),
        ("BBB-", "BBB+", 0.0),  # rating notches matter
        ("4.25%", "4.25%", 1.0),
        ("$500 million", "500 million", 1.0),
        ("March 2031.", "march 2031", 1.0),
        ("negative", "neutral", 0.0),
    ],
)
def test_exact_match(pred: str, gold: str, expected: float) -> None:
    assert m.exact_match(pred, gold) == expected


def test_token_f1_partial_overlap() -> None:
    assert m.token_f1("New Haven Connecticut", "New Haven") == pytest.approx(0.8)
    assert m.token_f1("Basel", "New Haven") == 0.0
    assert m.token_f1("", "") == 1.0


def test_field_counts_and_micro_f1() -> None:
    gold = {"company": "Northwind Capital", "ticker": "NWC", "revenue_musd": 1240}
    perfect = m.field_counts(
        {"company": "northwind capital", "ticker": "NWC", "revenue_musd": 1240.0}, gold
    )
    assert (perfect.tp, perfect.fp, perfect.fn) == (3, 0, 0)
    assert perfect.f1 == 1.0

    wrong_value = m.field_counts(
        {"company": "Northwind Capital", "ticker": "NWC", "revenue_musd": 12400}, gold
    )
    assert (wrong_value.tp, wrong_value.fp, wrong_value.fn) == (2, 1, 1)

    missing = m.field_counts(None, gold)
    assert (missing.tp, missing.fp, missing.fn) == (0, 0, 3)
    assert missing.f1 == 0.0

    assert m.micro_f1([perfect, wrong_value]) == pytest.approx(2 * 5 / 6 * 5 / 6 / (5 / 6 + 5 / 6))


def test_parse_json_strict_rejects_prose() -> None:
    assert m.parse_json_strict('{"a": 1}') == {"a": 1}
    assert m.parse_json_strict('Sure! {"a": 1}') is None
    assert m.parse_json_strict("[1, 2]") is None


def test_schema_validity() -> None:
    assert m.schema_valid({"ticker": "NWC", "revenue_musd": 1.0}, SCHEMA)
    assert not m.schema_valid({"ticker": "nwc", "revenue_musd": 1.0}, SCHEMA)
    assert not m.schema_valid({"ticker": "NWC"}, SCHEMA)
    assert not m.schema_valid(None, SCHEMA)


def test_percentile() -> None:
    values = list(range(1, 101))
    assert m.percentile(values, 50) == pytest.approx(50.5)
    assert m.percentile(values, 95) == pytest.approx(95.05)
    assert m.percentile([], 95) == 0.0
