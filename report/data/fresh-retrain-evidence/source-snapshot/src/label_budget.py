"""Manual-label budgets for chronological, delayed-label experiments.

The ledger deliberately contains counts and method-independent accounting, not
labels or features.  Selection code receives only the current available count;
the evaluator may later consume the JSONL audit log without exposing targets to
that selector.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path


UPDATING_METHODS = {"experience_replay", "ssf", "fresh_retrain"}
STATIC_METHOD = "static"


@dataclass(frozen=True)
class LabelUsage:
    """A complete label-accounting record for one already-scored chunk."""

    chunk_id: str
    chunk_size: int
    budget_rate: str
    fractional_carry_in: str
    nominal_allowance: int
    manual_allowance: int
    manual_requests: int
    manual_arrivals: int
    unused_manual_allowance: int
    disabled_static_allowance: int
    pseudo_labels: int
    fractional_carry_out: str
    cumulative_nominal_allowance: int
    cumulative_manual_allowance: int
    cumulative_manual_requests: int
    cumulative_manual_arrivals: int
    cumulative_unused_manual_allowance: int
    cumulative_pseudo_labels: int

    def as_dict(self) -> dict[str, str | int]:
        return asdict(self)


@dataclass(frozen=True)
class _PendingChunk:
    chunk_id: str
    chunk_size: int
    carry_in: Decimal
    nominal_allowance: int
    manual_allowance: int
    disabled_static_allowance: int


class LabelBudgetLedger:
    """Allocate and log one run's post-bootstrap labels without whole carryover.

    For updating methods, the allocation for a chunk of ``n`` flows is
    ``floor(carry_in + budget_rate * n)``.  Only the resulting fractional
    remainder is carried to the next chunk.  A selector may request fewer
    labels, but those unused whole labels expire at the end of the chunk.

    Static runs retain the nominal calculation for transparent reporting but
    receive a zero manual allowance and must request zero labels.
    """

    def __init__(self, *, budget_rate: float | str | Decimal, method: str) -> None:
        self._budget_rate = Decimal(str(budget_rate))
        if not Decimal("0") <= self._budget_rate <= Decimal("1"):
            raise ValueError("budget_rate must be between zero and one")
        if method not in UPDATING_METHODS | {STATIC_METHOD}:
            raise ValueError(f"unsupported method for label budgeting: {method}")

        self.method = method
        self._fractional_carry = Decimal("0")
        self._pending: _PendingChunk | None = None
        self.records: list[LabelUsage] = []

    @property
    def fractional_carry(self) -> Decimal:
        """The only budget quantity that may move from one chunk to the next."""
        return self._fractional_carry

    def start_chunk(self, *, chunk_id: str, chunk_size: int) -> int:
        """Open an already-scored chunk and return its selectable label maximum."""
        if self._pending is not None:
            raise RuntimeError("close the current chunk before starting another")
        if not chunk_id:
            raise ValueError("chunk_id must be non-empty")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")

        carry_in = self._fractional_carry
        entitlement = carry_in + self._budget_rate * Decimal(chunk_size)
        nominal_allowance = int(entitlement.to_integral_value(rounding=ROUND_FLOOR))
        self._fractional_carry = entitlement - Decimal(nominal_allowance)

        manual_allowance = nominal_allowance if self.method in UPDATING_METHODS else 0
        disabled_static_allowance = nominal_allowance - manual_allowance
        self._pending = _PendingChunk(
            chunk_id=chunk_id,
            chunk_size=chunk_size,
            carry_in=carry_in,
            nominal_allowance=nominal_allowance,
            manual_allowance=manual_allowance,
            disabled_static_allowance=disabled_static_allowance,
        )
        return manual_allowance

    def record_arrivals(self, *, manual_requests: int, pseudo_labels: int = 0) -> LabelUsage:
        """Close the chunk after delayed manual labels arrive before the next one.

        The frozen protocol assumes every request arrives in time for the next
        chunk, so ``manual_arrivals`` is intentionally identical to requests.
        Pseudo-labels are counted independently and never reduce manual budget.
        """
        pending = self._pending
        if pending is None:
            raise RuntimeError("start a chunk before recording labels")
        if manual_requests < 0 or pseudo_labels < 0:
            raise ValueError("label counts must be non-negative")
        if manual_requests > pending.manual_allowance:
            raise ValueError(
                f"manual requests ({manual_requests}) exceed this chunk's allowance "
                f"({pending.manual_allowance})"
            )

        unused = pending.manual_allowance - manual_requests
        prior = self.records[-1] if self.records else None
        usage = LabelUsage(
            chunk_id=pending.chunk_id,
            chunk_size=pending.chunk_size,
            budget_rate=str(self._budget_rate),
            fractional_carry_in=str(pending.carry_in),
            nominal_allowance=pending.nominal_allowance,
            manual_allowance=pending.manual_allowance,
            manual_requests=manual_requests,
            manual_arrivals=manual_requests,
            unused_manual_allowance=unused,
            disabled_static_allowance=pending.disabled_static_allowance,
            pseudo_labels=pseudo_labels,
            fractional_carry_out=str(self._fractional_carry),
            cumulative_nominal_allowance=(prior.cumulative_nominal_allowance if prior else 0)
            + pending.nominal_allowance,
            cumulative_manual_allowance=(prior.cumulative_manual_allowance if prior else 0)
            + pending.manual_allowance,
            cumulative_manual_requests=(prior.cumulative_manual_requests if prior else 0)
            + manual_requests,
            cumulative_manual_arrivals=(prior.cumulative_manual_arrivals if prior else 0)
            + manual_requests,
            cumulative_unused_manual_allowance=(
                prior.cumulative_unused_manual_allowance if prior else 0
            )
            + unused,
            cumulative_pseudo_labels=(prior.cumulative_pseudo_labels if prior else 0) + pseudo_labels,
        )
        self.records.append(usage)
        self._pending = None
        return usage

    def write_jsonl(self, path: Path) -> None:
        """Persist the per-chunk label ledger as a run artifact."""
        if self._pending is not None:
            raise RuntimeError("cannot write an incomplete ledger with an open chunk")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for record in self.records:
                stream.write(json.dumps(record.as_dict(), sort_keys=True) + "\n")
