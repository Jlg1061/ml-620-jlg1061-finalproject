import json
from decimal import Decimal

import pytest

from src.label_budget import LabelBudgetLedger


def test_fractional_remainders_carry_but_unused_whole_labels_expire(tmp_path) -> None:
    ledger = LabelBudgetLedger(budget_rate="0.001", method="experience_replay")

    assert ledger.start_chunk(chunk_id="a", chunk_size=400) == 0
    first = ledger.record_arrivals(manual_requests=0)
    assert first.fractional_carry_out == "0.400"

    assert ledger.start_chunk(chunk_id="b", chunk_size=400) == 0
    second = ledger.record_arrivals(manual_requests=0)
    assert second.fractional_carry_out == "0.800"

    assert ledger.start_chunk(chunk_id="c", chunk_size=200) == 1
    third = ledger.record_arrivals(manual_requests=0, pseudo_labels=7)
    assert third.unused_manual_allowance == 1
    assert third.cumulative_unused_manual_allowance == 1
    assert third.cumulative_pseudo_labels == 7
    assert ledger.fractional_carry == Decimal("0.000")

    # The expired whole label from c cannot make d's zero entitlement requestable.
    assert ledger.start_chunk(chunk_id="d", chunk_size=400) == 0
    ledger.record_arrivals(manual_requests=0)

    path = tmp_path / "label_usage.jsonl"
    ledger.write_jsonl(path)
    logged = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [record["manual_allowance"] for record in logged] == [0, 0, 1, 0]
    assert logged[2]["manual_arrivals"] == 0
    assert logged[2]["pseudo_labels"] == 7


def test_static_cannot_request_post_bootstrap_labels() -> None:
    ledger = LabelBudgetLedger(budget_rate="0.01", method="static")

    assert ledger.start_chunk(chunk_id="tue-002", chunk_size=20_000) == 0
    with pytest.raises(ValueError, match="exceed"):
        ledger.record_arrivals(manual_requests=1)

    record = ledger.record_arrivals(manual_requests=0)
    assert record.nominal_allowance == 200
    assert record.disabled_static_allowance == 200
    assert record.manual_requests == record.manual_arrivals == 0


def test_request_cannot_exceed_identical_replay_ssf_allowance() -> None:
    replay = LabelBudgetLedger(budget_rate="0.05", method="experience_replay")
    ssf = LabelBudgetLedger(budget_rate="0.05", method="ssf")

    assert replay.start_chunk(chunk_id="tue-002", chunk_size=20_000) == 1_000
    assert ssf.start_chunk(chunk_id="tue-002", chunk_size=20_000) == 1_000
    replay.record_arrivals(manual_requests=1_000)
    ssf_record = ssf.record_arrivals(manual_requests=0)
    assert ssf_record.unused_manual_allowance == 1_000
