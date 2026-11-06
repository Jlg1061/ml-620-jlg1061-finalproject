#!/usr/bin/env python3
"""Build the deterministic CICIDS2017 chunk manifest and bootstrap record.

This script reads only row identity, timestamp, and label fields. Labels are
used here to describe the hidden evaluation data and to define the explicitly
labeled bootstrap prefix; they are not written into a feature matrix or used
for later chunk selection.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S.%f"
DAY_FILES = (
    ("monday", "2017-07-03"),
    ("tuesday", "2017-07-04"),
    ("wednesday", "2017-07-05"),
    ("thursday", "2017-07-06"),
    ("friday", "2017-07-07"),
)
METADATA_COLUMNS = ["Timestamp", "Label"]


def as_sorted_dict(counter: Counter) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda item: str(item[0]))}


def family(label: str) -> str:
    """Collapse corrected-release attempted variants for retrospective reporting."""
    return label.removesuffix(" - Attempted")


def label_counts(frame: pd.DataFrame) -> tuple[int, int, Counter, Counter]:
    labels = frame["label_raw"]
    benign_count = int((labels == "BENIGN").sum())
    attack_labels = labels[labels != "BENIGN"]
    attack_count = int(len(attack_labels))
    raw_labels = Counter(attack_labels)
    families = Counter(family(label) for label in attack_labels)
    return benign_count, attack_count, raw_labels, families


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="directory containing daily corrected CSV files")
    parser.add_argument("--chunk-size", type=int, default=20_000)
    parser.add_argument("--bootstrap-min-attacks-in-chunk", type=int, default=100)
    parser.add_argument("--audit-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    args = parser.parse_args()
    if args.chunk_size < 1 or args.bootstrap_min_attacks_in_chunk < 1:
        raise ValueError("chunk size and bootstrap attack threshold must be positive")

    source_frames: list[pd.DataFrame] = []
    for source_file_index, (day, expected_date) in enumerate(DAY_FILES):
        path = args.input_dir / f"{day}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, usecols=METADATA_COLUMNS)
        frame["label_raw"] = frame["Label"].astype(str).str.strip()
        if frame["label_raw"].eq("nan").any():
            raise ValueError(f"missing label in {path}")
        # The corrected-release documentation specifies UTC.  Parse the
        # documented, timezone-less text strictly, then localize it explicitly
        # rather than accepting a machine-local timezone or a mixed format.
        parsed_timestamps = pd.to_datetime(
            frame["Timestamp"], format=TIMESTAMP_FORMAT, exact=True, errors="raise"
        )
        frame["timestamp_utc"] = parsed_timestamps.dt.tz_localize(
            "UTC", ambiguous="raise", nonexistent="raise"
        )
        observed_dates = frame["timestamp_utc"].dt.strftime("%Y-%m-%d")
        if not observed_dates.eq(expected_date).all():
            raise ValueError(f"timestamp day mismatch in {path}")

        # Original order is captured solely as the final deterministic tie
        # breaker, not as an observed chronological signal.
        frame["original_row_order"] = np.arange(len(frame), dtype=np.int64)
        frame["source_file_index"] = source_file_index
        source_frames.append(frame[["label_raw", "timestamp_utc", "source_file_index", "original_row_order"]])

    # This is a stable, global sort.  The parsed dates have already been
    # verified against their source filenames, but source-file order remains
    # an explicit tie breaker for identical UTC timestamps across files.
    stream = pd.concat(source_frames, ignore_index=True).sort_values(
        ["timestamp_utc", "source_file_index", "original_row_order"], kind="mergesort"
    )

    audit_rows: list[dict] = []
    chunk_index = 0
    for source_file_index, (day, _) in enumerate(DAY_FILES):
        path = args.input_dir / f"{day}.csv"
        frame = stream.loc[stream["source_file_index"] == source_file_index]
        for sequence_within_day, start in enumerate(range(0, len(frame), args.chunk_size)):
            chunk = frame.iloc[start : start + args.chunk_size]
            benign_count, attack_count, raw_labels, families = label_counts(chunk)
            audit_rows.append(
                {
                    "chunk_index": chunk_index,
                    "chunk_id": f"{day[:3]}-{sequence_within_day:03d}",
                    "source_file": path.name,
                    "source_file_index": source_file_index,
                    "day": day,
                    "sequence_within_day": sequence_within_day,
                    "start_utc": chunk["timestamp_utc"].iloc[0].isoformat(),
                    "end_utc": chunk["timestamp_utc"].iloc[-1].isoformat(),
                    "row_count": len(chunk),
                    "benign_count": benign_count,
                    "attack_count": attack_count,
                    "attack_family_counts": json.dumps(as_sorted_dict(families), sort_keys=True),
                    "raw_attack_label_counts": json.dumps(as_sorted_dict(raw_labels), sort_keys=True),
                }
            )
            chunk_index += 1

    bootstrap_end_index: int | None = None
    for row in audit_rows:
        if row["row_count"] == args.chunk_size and row["attack_count"] >= args.bootstrap_min_attacks_in_chunk:
            bootstrap_end_index = row["chunk_index"]
            break
    if bootstrap_end_index is None:
        raise RuntimeError("no full chunk satisfies the bootstrap attack threshold")

    for row in audit_rows:
        row["is_bootstrap"] = row["chunk_index"] <= bootstrap_end_index
        row["protocol_role"] = "bootstrap" if row["is_bootstrap"] else "test_then_update"

    bootstrap_rows = [row for row in audit_rows if row["is_bootstrap"]]
    bootstrap_attack_families: Counter = Counter()
    bootstrap_raw_labels: Counter = Counter()
    for row in bootstrap_rows:
        bootstrap_attack_families.update(json.loads(row["attack_family_counts"]))
        bootstrap_raw_labels.update(json.loads(row["raw_attack_label_counts"]))
    bootstrap_benign = sum(row["benign_count"] for row in bootstrap_rows)
    bootstrap_attack = sum(row["attack_count"] for row in bootstrap_rows)
    first_evaluation = next((row for row in audit_rows if not row["is_bootstrap"]), None)

    audit = pd.DataFrame(audit_rows)
    args.audit_csv.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.audit_csv, index=False)

    summary = {
        "schema": 1,
        "timestamp": {
            "source_column": "Timestamp",
            "format": TIMESTAMP_FORMAT,
            "timezone": "UTC",
            "ordering": ["timestamp_utc", "source_file", "original_row_order"],
        },
        "chunking": {
            "maximum_rows_per_chunk": args.chunk_size,
            "within_day_only": True,
            "total_chunks": len(audit_rows),
            "small_end_of_day_chunks_retained": [
                row["chunk_id"] for row in audit_rows if row["row_count"] < args.chunk_size
            ],
        },
        "bootstrap": {
            "rule": (
                "Start at monday.csv and end at the first full 20,000-flow chunk "
                "whose hidden audit labels contain at least 100 attack flows."
            ),
            "minimum_attack_examples_in_qualifying_chunk": args.bootstrap_min_attacks_in_chunk,
            "endpoint_chunk_id": bootstrap_rows[-1]["chunk_id"],
            "endpoint_utc": bootstrap_rows[-1]["end_utc"],
            "chunks": [row["chunk_id"] for row in bootstrap_rows],
            "labeled_calibration_cost": sum(row["row_count"] for row in bootstrap_rows),
            "benign_count": bootstrap_benign,
            "attack_count": bootstrap_attack,
            "attack_family_counts": as_sorted_dict(bootstrap_attack_families),
            "raw_attack_label_counts": as_sorted_dict(bootstrap_raw_labels),
            "separate_from_incoming_label_budgets": True,
        },
        "evaluation_stream": {
            "first_chunk_id": first_evaluation["chunk_id"] if first_evaluation else None,
            "chunk_count": sum(1 for row in audit_rows if not row["is_bootstrap"]),
            "rows": sum(row["row_count"] for row in audit_rows if not row["is_bootstrap"]),
        },
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
