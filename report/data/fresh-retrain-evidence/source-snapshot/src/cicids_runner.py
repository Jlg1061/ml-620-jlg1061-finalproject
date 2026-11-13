"""Data controller for leakage-safe CICIDS2017 chronological experiments."""

from __future__ import annotations

import json
import hashlib
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Callable, Iterator, ParamSpec, TypeVar

import numpy as np
import pandas as pd
import torch
import sklearn
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.continual import ChronologicalMethod, TrainingSettings
from src.label_budget import LabelBudgetLedger
from src.preprocessing import FixedBootstrapPreprocessor


TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S.%f"
DAY_FILES = (
    ("monday", "2017-07-03"),
    ("tuesday", "2017-07-04"),
    ("wednesday", "2017-07-05"),
    ("thursday", "2017-07-06"),
    ("friday", "2017-07-07"),
)


P = ParamSpec("P")
T = TypeVar("T", bound=dict[str, object])


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _atomic_torch_save(path: Path, value: object) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _checkpoint_signature(data: "CICIDSChronologicalData", method: str, budget: float, seed: int,
                          settings: TrainingSettings, device: str, chunks: set[str] | None,
                          tail: int | None, input_fingerprint: dict | None) -> dict:
    sources = [Path("src/cicids_runner.py"), Path("src/continual.py"), Path("src/models.py"),
               Path("src/preprocessing.py"), Path("src/label_budget.py"), Path("src/run.py")]
    return {
        "version": 1, "method": method, "budget": budget, "seed": seed,
        "settings": asdict(settings), "device": device, "torch": torch.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "python": sys.version, "cuda_device": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "inputs": input_fingerprint, "chunk_size": data.chunk_size,
        "features": data.feature_columns, "chunks": sorted(chunks) if chunks else None, "tail": tail,
        "data": [(day, (data.root / f"{day}.csv").stat().st_size,
                  (data.root / f"{day}.csv").stat().st_mtime_ns) for day, _ in DAY_FILES],
        "sources": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    }


def record_run_artifacts(function: Callable[P, T]) -> Callable[P, T]:
    """Persist run state even when an expensive experiment fails partway through."""

    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        output_dir = Path(kwargs["output_dir"])
        settings = kwargs["settings"]
        started_at = _utc_now()
        started = time.perf_counter()
        base = {
            "status": "running",
            "started_at_utc": started_at,
            "method": kwargs["method_name"],
            "budget_rate": kwargs["budget_rate"],
            "seed": kwargs["seed"],
            "training_settings": asdict(settings),
            "device": kwargs.get("device", "cpu"),
        }
        if kwargs.get("backend_signature") is not None:
            base["backend"] = kwargs["backend_signature"]
        if kwargs.get("memory_sample_size") is not None:
            base["initial_memory_sample"] = {"size": kwargs["memory_sample_size"],
                                             "seed": kwargs.get("memory_sample_seed", 42),
                                             "policy": "stratified-bootstrap-v1"}
        _write_json(output_dir / "run-status.json", base)
        try:
            result = function(*args, **kwargs)
        except BaseException as error:
            failed = {
                **base,
                "status": "failed",
                "finished_at_utc": _utc_now(),
                "runtime_seconds": time.perf_counter() - started,
                "exception_type": type(error).__name__,
                "exception_message": str(error),
                "traceback": traceback.format_exc(),
            }
            _write_json(output_dir / "run-status.json", failed)
            raise
        completed = {
            **base,
            "status": "completed",
            "finished_at_utc": _utc_now(),
            "runtime_seconds": time.perf_counter() - started,
            "result": result,
        }
        _write_json(output_dir / "run-status.json", completed)
        _write_json(output_dir / "run-summary.json", {**result, "runtime_seconds": completed["runtime_seconds"]})
        return result

    return wrapped


@dataclass
class RawChunk:
    chunk_id: str
    source_file: str
    original_row_order: np.ndarray
    features: pd.DataFrame
    labels: np.ndarray


class CICIDSChronologicalData:
    """Read/sort one day at a time; labels are kept outside model interfaces."""

    def __init__(self, root: Path, *, excluded_columns: list[str], chunk_size: int = 20_000) -> None:
        self.root = root
        self.excluded_columns = set(excluded_columns)
        self.chunk_size = chunk_size
        header = pd.read_csv(root / "monday.csv", nrows=0).columns.tolist()
        self.feature_columns = [column for column in header if column not in self.excluded_columns]
        if len(self.feature_columns) != 82:
            raise ValueError(f"expected 82 CICIDS2017 model features, found {len(self.feature_columns)}")
        self._bootstrap_end: str | None = None

    def _day_chunks(self, day: str, expected_date: str) -> Iterator[RawChunk]:
        path = self.root / f"{day}.csv"
        columns = self.feature_columns + ["Timestamp", "Label"]
        frame = pd.read_csv(path, usecols=columns, low_memory=False)
        parsed = pd.to_datetime(frame["Timestamp"], format=TIMESTAMP_FORMAT, exact=True, errors="raise")
        timestamps = parsed.dt.tz_localize("UTC", ambiguous="raise", nonexistent="raise")
        if not timestamps.dt.strftime("%Y-%m-%d").eq(expected_date).all():
            raise ValueError(f"timestamp/day mismatch in {path}")
        frame["_timestamp"] = timestamps
        frame["_original_row_order"] = np.arange(len(frame), dtype=np.int64)
        frame = frame.sort_values(["_timestamp", "_original_row_order"], kind="mergesort")
        labels = frame["Label"].astype(str).str.strip().ne("BENIGN").astype(np.int64).to_numpy()
        features = frame.loc[:, self.feature_columns]
        original_rows = frame["_original_row_order"].to_numpy(dtype=np.int64)
        for sequence, start in enumerate(range(0, len(frame), self.chunk_size)):
            end = start + self.chunk_size
            yield RawChunk(
                chunk_id=f"{day[:3]}-{sequence:03d}",
                source_file=path.name,
                original_row_order=original_rows[start:end],
                features=features.iloc[start:end].reset_index(drop=True),
                labels=labels[start:end],
            )

    def iter_chunks(self) -> Iterator[RawChunk]:
        for day, expected_date in DAY_FILES:
            yield from self._day_chunks(day, expected_date)

    def bootstrap(self) -> RawChunk:
        """Build the frozen contiguous prefix using labels only for that prefix rule."""
        parts: list[RawChunk] = []
        for chunk in self.iter_chunks():
            parts.append(chunk)
            if len(chunk.labels) == self.chunk_size and int(chunk.labels.sum()) >= 100:
                self._bootstrap_end = chunk.chunk_id
                return RawChunk(
                    chunk_id="bootstrap",
                    source_file="multiple",
                    original_row_order=np.concatenate([part.original_row_order for part in parts]),
                    features=pd.concat([part.features for part in parts], ignore_index=True),
                    labels=np.concatenate([part.labels for part in parts]),
                )
        raise RuntimeError("no qualifying full bootstrap chunk")

    def iter_evaluation(self) -> Iterator[RawChunk]:
        if self._bootstrap_end is None:
            raise RuntimeError("call bootstrap before iterating evaluation chunks")
        passed_bootstrap = False
        for chunk in self.iter_chunks():
            if not passed_bootstrap:
                passed_bootstrap = chunk.chunk_id == self._bootstrap_end
                continue
            yield chunk

    def all_rows(self) -> RawChunk:
        chunks = list(self.iter_chunks())
        return RawChunk(
            chunk_id="all",
            source_file="multiple",
            original_row_order=np.concatenate([chunk.original_row_order for chunk in chunks]),
            features=pd.concat([chunk.features for chunk in chunks], ignore_index=True),
            labels=np.concatenate([chunk.labels for chunk in chunks]),
        )


def _write_predictions(path: Path, chunk: RawChunk, scores: np.ndarray, threshold: float) -> None:
    """Persist pre-update outputs only; targets deliberately do not appear here."""
    path.parent.mkdir(parents=True, exist_ok=True)
    prediction = pd.DataFrame(
        {
            "chunk_id": chunk.chunk_id,
            "source_file": chunk.source_file,
            "original_row_order": chunk.original_row_order,
            "score": scores,
            "prediction": (scores >= threshold).astype(np.int64),
        }
    )
    prediction.to_csv(path, index=False)


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")


def stratified_bootstrap_positions(labels: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Deterministically sample a class-proportional, already-labeled buffer."""
    labels = np.asarray(labels)
    if not 0 < size <= len(labels) or not np.isin(labels, [0, 1]).all():
        raise ValueError("invalid bootstrap memory size or binary labels")
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    positive_count = int(np.floor(size * len(positive) / len(labels) + 0.5))
    negative_count = size - positive_count
    if positive_count > len(positive) or negative_count > len(negative):
        raise ValueError("stratified memory allocation exceeds bootstrap class counts")
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(negative, negative_count, replace=False),
                                   rng.choice(positive, positive_count, replace=False)])).astype(np.int64)


def _metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | int | None]:
    prediction = (scores >= threshold).astype(np.int64)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    average_precision = float(average_precision_score(labels, scores)) if positives else None
    return {
        "precision": float(precision_score(labels, prediction, zero_division=0)),
        "recall": float(recall_score(labels, prediction, zero_division=0)) if positives else None,
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "false_negative_rate": float(((labels == 1) & (prediction == 0)).sum() / positives) if positives else None,
        "false_positive_rate": float(((labels == 0) & (prediction == 1)).sum() / negatives) if negatives else None,
        "attack_count": positives,
        "average_precision": average_precision,
        "pr_auc": average_precision,  # Historical key is average precision, not trapezoidal PR-AUC.
    }


@record_run_artifacts
def run_chronological(
    *,
    data: CICIDSChronologicalData,
    method_name: str,
    budget_rate: float,
    seed: int,
    output_dir: Path,
    settings: TrainingSettings,
    evaluation_chunk_ids: set[str] | None = None,
    smoke_bootstrap_tail: int | None = None,
    device: str = "cpu",
    checkpoint: bool = False,
    resume: bool = False,
    input_fingerprint: dict | None = None,
    method_factory: Callable = ChronologicalMethod,
    backend_signature: dict | None = None,
    memory_sample_size: int | None = None,
    memory_sample_seed: int = 42,
    selection_provider: Callable | None = None,
) -> dict[str, object]:
    """Execute one delayed-label chronological run and write auditable artifacts."""
    bootstrap = data.bootstrap()
    preprocessor = FixedBootstrapPreprocessor(data.feature_columns).fit_bootstrap(bootstrap.features)
    preprocessor.save(output_dir / "preprocessor.joblib")
    model_bootstrap = bootstrap
    memory_capacity = len(bootstrap.labels)
    if smoke_bootstrap_tail is not None:
        if smoke_bootstrap_tail < 2:
            raise ValueError("smoke bootstrap tail must contain at least two rows")
        model_bootstrap = RawChunk(
            "smoke-bootstrap-tail", "multiple", bootstrap.original_row_order[-smoke_bootstrap_tail:],
            bootstrap.features.iloc[-smoke_bootstrap_tail:].reset_index(drop=True), bootstrap.labels[-smoke_bootstrap_tail:],
        )
        memory_capacity = len(model_bootstrap.labels)
    memory_indices = None
    if memory_sample_size is not None:
        if smoke_bootstrap_tail is not None:
            raise ValueError("sampled production memory and smoke bootstrap tail cannot be combined")
        memory_indices = stratified_bootstrap_positions(model_bootstrap.labels, memory_sample_size, memory_sample_seed)
        memory_capacity = memory_sample_size
    bootstrap_values = preprocessor.transform(model_bootstrap.features)
    model = method_factory(
        method=method_name, input_dim=bootstrap_values.shape[1], settings=settings, seed=seed,
        memory_capacity=memory_capacity,
        device=device,
    )
    ledger = LabelBudgetLedger(budget_rate=budget_rate, method=method_name)
    updates: list[dict[str, object]] = []
    metrics: list[dict[str, object]] = []
    base_path = output_dir / "checkpoint.pt"
    training_path = output_dir / "training-checkpoint.pt"
    signature = _checkpoint_signature(data, method_name, budget_rate, seed, settings, device,
                                      evaluation_chunk_ids, smoke_bootstrap_tail, input_fingerprint) if checkpoint else None
    if signature is not None and backend_signature is not None:
        signature["backend"] = backend_signature
    if signature is not None and memory_sample_size is not None:
        signature["memory_sample"] = {"size": memory_sample_size, "seed": memory_sample_seed, "policy": "stratified-bootstrap-v1"}
    if checkpoint and not resume and (base_path.exists() or training_path.exists()):
        raise FileExistsError("checkpoint already exists; use --resume or a new output directory")
    if resume and not (base_path.exists() or training_path.exists()):
        raise FileNotFoundError("no checkpoint found to resume")

    base = torch.load(base_path, map_location="cpu", weights_only=False) if resume and base_path.exists() else None
    training = torch.load(training_path, map_location="cpu", weights_only=False) if resume and training_path.exists() else None
    for saved in (base, training):
        if saved is not None and saved["signature"] != signature:
            raise ValueError("checkpoint does not match this run's code, data, settings, or environment")
    if memory_indices is not None:
        memory_path = output_dir / "bootstrap-memory.csv"
        sample = pd.DataFrame({"bootstrap_position": memory_indices, "label": model_bootstrap.labels[memory_indices]})
        if resume and memory_path.exists():
            prior_sample = pd.read_csv(memory_path)
            if not prior_sample.equals(sample):
                raise ValueError("saved bootstrap memory sample does not match the current input")
        elif resume:
            raise FileNotFoundError("saved bootstrap memory sample is missing")
        else:
            sample.to_csv(memory_path, index=False)
            _write_json(output_dir / "bootstrap-memory-summary.json", {
                "sampling": "stratified-bootstrap-v1", "seed": memory_sample_seed,
                "size": len(memory_indices), "attacks": int(sample["label"].sum()),
                "benign": int(len(sample) - sample["label"].sum()),
            })
    if base is not None and training is not None and (training["stage"] == "bootstrap" or training["stage"] in base["completed"]):
        # A crash can occur after committing the base but before deleting the
        # now-obsolete in-progress epoch checkpoint.
        training = None

    def save_base(completed: list[str]) -> None:
        if not checkpoint:
            return
        _atomic_torch_save(base_path, {
            "signature": signature, "completed": completed, "model": model.model.state_dict(),
            "memory": model.memory, "numpy_rng": model.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(model.device) if model.device.type == "cuda" else None,
            "ledger": ledger, "updates": updates, "metrics": metrics,
        })
        training_path.unlink(missing_ok=True)
        _write_json(output_dir / "checkpoint-progress.json", {"completed_chunks": len(completed), "stage": "between_chunks"})

    def prepare_training(stage: str) -> None:
        model.resume_training = training["state"] if training is not None and training["stage"] == stage else None
        if checkpoint:
            def save_training(state: dict) -> None:
                _atomic_torch_save(training_path, {"signature": signature, "stage": stage, "state": state})
                _write_json(output_dir / "checkpoint-progress.json", {"completed_chunks": len(completed), "stage": stage, "epoch": state["epoch"]})
            model.checkpoint_training = save_training

    completed: list[str] = []
    if base is None:
        if training is not None and training["stage"] != "bootstrap":
            raise ValueError("training checkpoint has no matching completed-chunk checkpoint")
        prepare_training("bootstrap")
        model.fit_bootstrap(bootstrap_values, model_bootstrap.labels, memory_indices=memory_indices)
        if checkpoint:
            _atomic_torch_save(output_dir / "bootstrap-model.pt", {"model": model.model.state_dict()})
        save_base(completed)
        training = None
    else:
        completed = base["completed"]
        model.model.load_state_dict(base["model"])
        model.memory = base["memory"]
        model.rng.bit_generator.state = base["numpy_rng"]
        torch.set_rng_state(base["torch_rng"])
        if model.device.type == "cuda":
            torch.cuda.set_rng_state(base["cuda_rng"], model.device)
        ledger, updates, metrics = base["ledger"], base["updates"], base["metrics"]
    pending_chunks = set(evaluation_chunk_ids) if evaluation_chunk_ids is not None else None
    if pending_chunks is not None:
        pending_chunks.difference_update(completed)
    remaining_completed = list(completed)
    for chunk in data.iter_evaluation():
        if remaining_completed:
            if chunk.chunk_id == remaining_completed[0]:
                remaining_completed.pop(0)
            elif evaluation_chunk_ids is None:
                raise ValueError("checkpoint chunk order does not match input stream")
            continue
        if pending_chunks is not None and chunk.chunk_id not in pending_chunks:
            continue
        if training is not None and training["stage"] != chunk.chunk_id:
            raise ValueError("training checkpoint does not match the next chunk")
        prepare_training(chunk.chunk_id)
        values = preprocessor.transform(chunk.features)
        scores = model.score(values)
        prediction_path = output_dir / "predictions" / f"{chunk.chunk_id}.csv"
        _write_predictions(prediction_path, chunk, scores, settings.threshold)
        if not prediction_path.is_file():
            raise RuntimeError("prediction artifact must exist before label selection")
        allowance = ledger.start_chunk(chunk_id=chunk.chunk_id, chunk_size=len(chunk.labels))
        selected = (model.select(values, scores, allowance) if selection_provider is None else
                    selection_provider(chunk.chunk_id, chunk.source_file, chunk.original_row_order, allowance))
        if len(selected) > allowance:
            raise RuntimeError("method selected more labels than its frozen chunk allowance")
        if len(np.unique(selected)) != len(selected) or (len(selected) and (selected.min() < 0 or selected.max() >= len(chunk.labels))):
            raise RuntimeError("selected indices must be unique and within the current chunk")
        selected_dir = output_dir / "selected"
        selected_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"chunk_id": chunk.chunk_id, "source_file": chunk.source_file,
                      "chunk_position": selected, "original_row_order": chunk.original_row_order[selected]}).to_csv(
                          selected_dir / f"{chunk.chunk_id}.csv", index=False)
        # This is the sole release of chunk labels into a method: selected
        # analysts' labels arrive after prediction persistence.
        update = model.update_after_arrivals(
            chunk_id=chunk.chunk_id, values=values, scores=scores, selected=selected, labels=chunk.labels[selected]
        )
        if model.memory is not None and update.memory_size > model.memory.capacity:
            raise RuntimeError("method exceeded its fixed memory capacity")
        ledger.record_arrivals(manual_requests=len(selected), pseudo_labels=update.pseudo_labels)
        updates.append(update.as_dict())
        metrics.append({"chunk_id": chunk.chunk_id, "rows": len(chunk.labels), **_metrics(chunk.labels, scores, settings.threshold)})
        completed.append(chunk.chunk_id)
        save_base(completed)
        training = None
        if pending_chunks is not None:
            pending_chunks.remove(chunk.chunk_id)
            if not pending_chunks:
                break
    if pending_chunks:
        raise ValueError(f"requested evaluation chunks were not found: {sorted(pending_chunks)}")
    if remaining_completed:
        raise ValueError("checkpoint contains chunks missing from the input stream")
    ledger.write_jsonl(output_dir / "label_usage.jsonl")
    _write_jsonl(output_dir / "updates.jsonl", updates)
    _write_jsonl(output_dir / "metrics.jsonl", metrics)
    return {
        "method": method_name,
        "budget_rate": budget_rate,
        "seed": seed,
        "bootstrap_rows_for_preprocessing": len(bootstrap.labels),
        "bootstrap_rows_for_model": len(model_bootstrap.labels),
        "evaluation_chunks": len(metrics),
        "output_dir": str(output_dir),
    }


def run_random_static_reference(
    *, data: CICIDSChronologicalData, seed: int, output_dir: Path, settings: TrainingSettings, device: str = "cpu"
) -> dict[str, object]:
    """A descriptive, size-matched random static reference; never a stream method."""
    bootstrap = data.bootstrap()
    all_rows = data.all_rows()
    train_index, test_index = train_test_split(
        np.arange(len(all_rows.labels)), train_size=len(bootstrap.labels), stratify=all_rows.labels, random_state=seed
    )
    train_features = all_rows.features.iloc[train_index].reset_index(drop=True)
    test_features = all_rows.features.iloc[test_index].reset_index(drop=True)
    preprocessor = FixedBootstrapPreprocessor(data.feature_columns).fit_bootstrap(train_features)
    preprocessor.save(output_dir / "preprocessor.joblib")
    train_values, test_values = preprocessor.transform(train_features), preprocessor.transform(test_features)
    model = ChronologicalMethod(
        method="static", input_dim=train_values.shape[1], settings=settings, seed=seed, memory_capacity=len(train_values), device=device
    )
    model.fit_bootstrap(train_values, all_rows.labels[train_index])
    scores = model.score(test_values)
    random_chunk = RawChunk("random-test", "stratified-random", all_rows.original_row_order[test_index], test_features, all_rows.labels[test_index])
    _write_predictions(output_dir / "predictions.csv", random_chunk, scores, settings.threshold)
    record = {
        "split": "stratified_random_static_reference",
        "seed": seed,
        "train_rows": len(train_index),
        "test_rows": len(test_index),
        **_metrics(all_rows.labels[test_index], scores, settings.threshold),
    }
    (output_dir / "metrics.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record
