#!/usr/bin/env python3
"""Audit a timestamped CICIDS2017 flow release without changing its CSV files.

The audit deliberately treats capture metadata and labels as non-features.  It
also reports, but does not remove, missing values, infinities, and duplicate
flow-record fingerprints.  The report is evidence for a later preprocessing
decision, not a transformed dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


CHUNK_ROWS = 100_000
REQUIRED_COLUMNS = {
    "id",
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Timestamp",
    "Label",
    "Attempted Category",
}
# Excluded from all prediction methods. Ports and addresses are capture-specific
# identity/service shortcuts; Attempted Category is derived from labelling logic.
EXCLUDED_FEATURES = {
    "id",
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Timestamp",
    "Label",
    "Attempted Category",
}
EXPECTED_DAYS = {
    "monday": "2017-07-03",
    "tuesday": "2017-07-04",
    "wednesday": "2017-07-05",
    "thursday": "2017-07-06",
    "friday": "2017-07-07",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_counter(counter: Counter) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda item: str(item[0]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="directory containing monday.csv through friday.csv")
    parser.add_argument("--archive", type=Path, help="source ZIP; its SHA-256 is included when supplied")
    parser.add_argument("--output", type=Path, required=True, help="write the JSON audit report here")
    args = parser.parse_args()

    files = [args.input_dir / f"{day}.csv" for day in EXPECTED_DAYS]
    missing_files = [str(path) for path in files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(f"missing expected daily CSV files: {missing_files}")

    headers: dict[str, list[str]] = {}
    for path in files:
        headers[path.name] = list(pd.read_csv(path, nrows=0).columns)
    reference_columns = headers[files[0].name]
    mismatched_headers = {
        name: columns for name, columns in headers.items() if columns != reference_columns
    }
    duplicate_header_columns = [
        column for column, count in Counter(reference_columns).items() if count > 1
    ]
    missing_required = sorted(REQUIRED_COLUMNS - set(reference_columns))
    if missing_required:
        raise ValueError(f"required columns are absent: {missing_required}")

    feature_columns = [column for column in reference_columns if column not in EXCLUDED_FEATURES]
    numeric_feature_columns = feature_columns.copy()
    global_labels: Counter = Counter()
    global_attempted_categories: Counter = Counter()
    global_missing: Counter = Counter()
    global_non_finite: Counter = Counter()
    global_non_numeric: Counter = Counter()
    global_seen_fingerprints: set[int] = set()
    global_seen_feature_fingerprints: set[int] = set()
    per_file: list[dict] = []

    for path in files:
        day = path.stem
        row_count = 0
        labels: Counter = Counter()
        attempted_categories: Counter = Counter()
        missing: Counter = Counter()
        non_finite: Counter = Counter()
        non_numeric: Counter = Counter()
        timestamp_parse_failures = 0
        timestamp_wrong_day = 0
        timestamp_min: pd.Timestamp | None = None
        timestamp_max: pd.Timestamp | None = None
        timestamp_order_violations = 0
        previous_timestamp: pd.Timestamp | None = None
        local_seen_fingerprints: set[int] = set()
        local_seen_feature_fingerprints: set[int] = set()
        duplicate_without_id_within_file = 0
        duplicate_without_id_prior_file = 0
        duplicate_features_within_file = 0
        duplicate_features_prior_file = 0

        for chunk in pd.read_csv(path, chunksize=CHUNK_ROWS, low_memory=False):
            row_count += len(chunk)
            missing.update(chunk.isna().sum().astype(int).to_dict())
            labels.update(chunk["Label"].fillna("<missing>").astype(str).str.strip())
            attempted_categories.update(
                chunk["Attempted Category"].fillna("<missing>").astype(str).str.strip()
            )

            timestamps = pd.to_datetime(chunk["Timestamp"], errors="coerce", utc=True)
            timestamp_parse_failures += int(timestamps.isna().sum())
            valid_timestamps = timestamps.dropna()
            if not valid_timestamps.empty:
                chunk_min = valid_timestamps.min()
                chunk_max = valid_timestamps.max()
                timestamp_min = chunk_min if timestamp_min is None else min(timestamp_min, chunk_min)
                timestamp_max = chunk_max if timestamp_max is None else max(timestamp_max, chunk_max)
                timestamp_wrong_day += int(
                    (valid_timestamps.dt.strftime("%Y-%m-%d") != EXPECTED_DAYS[day]).sum()
                )
                values = valid_timestamps.to_numpy()
                timestamp_order_violations += int((values[1:] < values[:-1]).sum())
                if previous_timestamp is not None and values[0] < previous_timestamp:
                    timestamp_order_violations += 1
                previous_timestamp = values[-1]

            for column in numeric_feature_columns:
                original = chunk[column]
                numeric = pd.to_numeric(original, errors="coerce")
                non_numeric[column] += int((original.notna() & numeric.isna()).sum())
                numeric_values = numeric.to_numpy(dtype="float64", na_value=np.nan)
                non_finite[column] += int(np.isinf(numeric_values).sum())

            # `id` is a generated row identifier. Excluding it finds repeated
            # flow records instead of being masked by different row IDs.
            fingerprints = pd.util.hash_pandas_object(
                chunk.drop(columns=["id"]), index=False, categorize=False
            ).to_numpy(dtype="uint64")
            for fingerprint in fingerprints:
                value = int(fingerprint)
                if value in local_seen_fingerprints:
                    duplicate_without_id_within_file += 1
                elif value in global_seen_fingerprints:
                    duplicate_without_id_prior_file += 1
                local_seen_fingerprints.add(value)
                global_seen_fingerprints.add(value)

            # This second view ignores all capture identity, label, and
            # timestamp fields. It detects identical predictive vectors even
            # when their raw flow records differ.
            feature_fingerprints = pd.util.hash_pandas_object(
                chunk[feature_columns], index=False, categorize=False
            ).to_numpy(dtype="uint64")
            for fingerprint in feature_fingerprints:
                value = int(fingerprint)
                if value in local_seen_feature_fingerprints:
                    duplicate_features_within_file += 1
                elif value in global_seen_feature_fingerprints:
                    duplicate_features_prior_file += 1
                local_seen_feature_fingerprints.add(value)
                global_seen_feature_fingerprints.add(value)

        global_labels.update(labels)
        global_attempted_categories.update(attempted_categories)
        global_missing.update(missing)
        global_non_finite.update(non_finite)
        global_non_numeric.update(non_numeric)
        per_file.append(
            {
                "file": path.name,
                "sha256": sha256(path),
                "rows": row_count,
                "columns": len(reference_columns),
                "timestamp": {
                    "parse_failures": timestamp_parse_failures,
                    "wrong_day": timestamp_wrong_day,
                    "min_utc": timestamp_min.isoformat() if timestamp_min is not None else None,
                    "max_utc": timestamp_max.isoformat() if timestamp_max is not None else None,
                    "adjacent_order_violations": timestamp_order_violations,
                },
                "labels": json_counter(labels),
                "attempted_categories": json_counter(attempted_categories),
                "missing_values": json_counter(Counter({k: v for k, v in missing.items() if v})),
                "infinite_values": json_counter(Counter({k: v for k, v in non_finite.items() if v})),
                "non_numeric_feature_values": json_counter(
                    Counter({k: v for k, v in non_numeric.items() if v})
                ),
                "duplicate_flow_record_fingerprints_excluding_id": {
                    "within_file": duplicate_without_id_within_file,
                    "matching_a_prior_file": duplicate_without_id_prior_file,
                },
                "duplicate_predictive_feature_fingerprints": {
                    "within_file": duplicate_features_within_file,
                    "matching_a_prior_file": duplicate_features_prior_file,
                },
            }
        )

    report = {
        "audit_schema": 1,
        "input_directory": str(args.input_dir),
        "archive": {
            "path": str(args.archive),
            "sha256": sha256(args.archive),
        }
        if args.archive
        else None,
        "header": {
            "column_count": len(reference_columns),
            "columns": reference_columns,
            "mismatched_headers": mismatched_headers,
            "duplicate_column_names": duplicate_header_columns,
            "missing_required_columns": missing_required,
        },
        "prediction_task": {
            "target_column": "Label",
            "benign_label": "BENIGN",
            "binary_mapping": "0 when Label == BENIGN after stripping; 1 for every other documented label",
            "retrospective_attack_family_column": "Label",
            "excluded_columns": sorted(EXCLUDED_FEATURES),
            "retained_feature_columns": feature_columns,
            "retained_feature_count": len(feature_columns),
            "availability": "CICFlowMeter flow summaries; available only after a flow has completed.",
        },
        "files": per_file,
        "totals": {
            "rows": sum(item["rows"] for item in per_file),
            "labels": json_counter(global_labels),
            "attempted_categories": json_counter(global_attempted_categories),
            "missing_values": json_counter(Counter({k: v for k, v in global_missing.items() if v})),
            "infinite_values": json_counter(
                Counter({k: v for k, v in global_non_finite.items() if v})
            ),
            "non_numeric_feature_values": json_counter(
                Counter({k: v for k, v in global_non_numeric.items() if v})
            ),
            "unique_flow_record_fingerprints_excluding_id": len(global_seen_fingerprints),
            "unique_predictive_feature_fingerprints": len(global_seen_feature_fingerprints),
        },
        "notes": [
            "Duplicate counts are 64-bit pandas row-fingerprint matches. The flow-record view excludes only generated id; the predictive-feature view excludes all declared metadata and labels. Both are audit signals and should be confirmed before deletion.",
            "Timestamp ordering violations describe source-row order only. Chronological experiments must sort by the parsed UTC Timestamp, never rely on CSV row order.",
            "This report does not impute, drop, normalize, deduplicate, or relabel any row.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
