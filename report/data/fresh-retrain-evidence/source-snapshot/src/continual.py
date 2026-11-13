"""Chronological static, replay, and SSF-style methods.

Methods never receive a chunk's full target vector.  The controller first
scores and persists predictions, calls ``select`` with features and scores,
then passes only the requested labels to ``update_after_arrivals``.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import torch
from scipy.stats import ks_2samp
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import SSFCompatibleAutoencoderClassifier, ssf_info_nce_loss


@dataclass(frozen=True)
class TrainingSettings:
    batch_size: int = 128
    learning_rate: float = 0.001
    bootstrap_epochs: int = 200
    update_epochs: int = 180
    temperature: float = 0.02
    threshold: float = 0.5
    lwf_lambda: float = 0.5
    new_sample_weight: float = 60.0
    replay_sample_size: int = 4096
    mask_bins: int = 10
    mask_steps: int = 100
    old_mask_learning_rate: float = 24.0
    new_mask_learning_rate: float = 50.0
    drift_p_value: float = 0.05
    max_training_examples: int | None = None


@dataclass(frozen=True)
class UpdateRecord:
    chunk_id: str
    method: str
    drift_detected: bool | None
    manual_labels: int
    pseudo_labels: int
    memory_size: int
    memory_benign: int
    memory_attack: int
    memory_bootstrap: int
    memory_manual: int
    memory_pseudo: int
    training_examples: int
    update_seconds: float
    mask_backend: str | None = None
    training_seed: int | None = None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class FixedMemory:
    """A fixed-capacity labeled/pseudo-labeled memory with deterministic FIFO age."""

    def __init__(self, values: np.ndarray, labels: np.ndarray, capacity: int) -> None:
        if capacity < len(values):
            raise ValueError("memory capacity cannot be below bootstrap size")
        self.capacity = capacity
        self.values = np.asarray(values, dtype=np.float32).copy()
        self.labels = np.asarray(labels, dtype=np.int64).copy()
        self.provenance = np.full(len(values), "bootstrap", dtype="U10")
        self.new_mask = np.zeros(len(values), dtype=np.float32)
        self.age = np.arange(len(values), dtype=np.int64)
        self._next_age = len(values)

    def remove(self, indices: np.ndarray) -> None:
        unique = np.unique(np.asarray(indices, dtype=np.int64))
        if len(unique) == 0:
            return
        if unique.min() < 0 or unique.max() >= len(self.values):
            raise IndexError("memory removal index is out of bounds")
        keep = np.ones(len(self.values), dtype=bool)
        keep[unique] = False
        self.values, self.labels = self.values[keep], self.labels[keep]
        self.provenance, self.new_mask, self.age = (
            self.provenance[keep],
            self.new_mask[keep],
            self.age[keep],
        )

    def add(self, values: np.ndarray, labels: np.ndarray, provenance: str, *, is_new: bool = False) -> None:
        values = np.asarray(values, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64)
        if len(values) != len(labels):
            raise ValueError("memory values and labels must have equal length")
        if len(self.values) + len(values) > self.capacity:
            raise ValueError("memory addition exceeds fixed capacity")
        self.values = np.concatenate([self.values, values])
        self.labels = np.concatenate([self.labels, labels])
        self.provenance = np.concatenate(
            [self.provenance, np.full(len(values), provenance, dtype="U10")]
        )
        self.new_mask = np.concatenate([self.new_mask, np.full(len(values), is_new, dtype=np.float32)])
        self.age = np.concatenate([self.age, np.arange(self._next_age, self._next_age + len(values))])
        self._next_age += len(values)

    def fifo_indices(self, count: int) -> np.ndarray:
        return np.argsort(self.age, kind="stable")[:count]

    def sample_indices(self, count: int, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(len(self.values), size=min(count, len(self.values)), replace=False)

    def composition(self) -> dict[str, int]:
        return {
            "memory_size": int(len(self.values)),
            "memory_benign": int((self.labels == 0).sum()),
            "memory_attack": int((self.labels == 1).sum()),
            "memory_bootstrap": int((self.provenance == "bootstrap").sum()),
            "memory_manual": int((self.provenance == "manual").sum()),
            "memory_pseudo": int((self.provenance == "pseudo").sum()),
        }

    def mark_all_old(self) -> None:
        self.new_mask.fill(0)


def _as_tensor(values: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32, device=device)


def score_model(
    model: SSFCompatibleAutoencoderClassifier,
    values: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            batch = _as_tensor(values[start : start + batch_size], device)
            scores.append(model(batch)[2].squeeze(1).cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def train_classifier(
    model: SSFCompatibleAutoencoderClassifier,
    values: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int,
    settings: TrainingSettings,
    device: torch.device,
    rng: np.random.Generator,
    teacher: SSFCompatibleAutoencoderClassifier | None = None,
    new_mask: np.ndarray | None = None,
    resume_training: dict | None = None,
    checkpoint_training: Callable[[dict], None] | None = None,
    contrastive_loss: Callable = ssf_info_nce_loss,
) -> int:
    """Train the shared model using the released SSF loss family."""
    if new_mask is None:
        new_mask = np.zeros(len(values), dtype=np.float32)
    else:
        new_mask = np.asarray(new_mask, dtype=np.float32)
        if len(new_mask) != len(values):
            raise ValueError("new_mask must align with training values")
    if settings.max_training_examples is not None and len(values) > settings.max_training_examples:
        chosen = np.sort(rng.choice(len(values), size=settings.max_training_examples, replace=False))
        values, labels, new_mask = values[chosen], labels[chosen], new_mask[chosen]
    if len(values) == 0 or epochs == 0:
        return len(values)
    dataset = TensorDataset(
        torch.as_tensor(values, dtype=torch.float32),
        torch.as_tensor(labels, dtype=torch.long),
        torch.as_tensor(new_mask, dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(int(rng.integers(0, 2**31 - 1)))
    loader = DataLoader(dataset, batch_size=settings.batch_size, shuffle=True, generator=generator)
    optimizer = torch.optim.SGD(model.parameters(), lr=settings.learning_rate)
    start_epoch = 0
    if resume_training is not None:
        model.load_state_dict(resume_training["model"])
        optimizer.load_state_dict(resume_training["optimizer"])
        generator.set_state(resume_training["generator"])
        rng.bit_generator.state = resume_training["numpy_rng"]
        torch.set_rng_state(resume_training["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(resume_training["cuda_rng"], device)
        start_epoch = resume_training["epoch"]
    bce = nn.BCELoss(reduction="none")
    model.train()
    if teacher is not None:
        teacher.eval()
    for epoch in range(start_epoch, epochs):
        for inputs, targets, incoming in loader:
            inputs, targets, incoming = inputs.to(device), targets.to(device), incoming.to(device)
            optimizer.zero_grad()
            _, reconstruction, probability = model(inputs)
            contrastive = contrastive_loss(
                reconstruction, targets, temperature=settings.temperature,
                new_sample_mask=incoming, new_sample_weight=settings.new_sample_weight,
            )
            classification = bce(probability.squeeze(1), targets.float())
            # The released UNSW code weights manually labeled incoming samples;
            # replayed/bootstrap/pseudo samples retain a zero new-mask.
            classification = (classification * (1 + (settings.new_sample_weight - 1) * incoming)).mean()
            loss = contrastive + classification
            if teacher is not None:
                with torch.no_grad():
                    old_probability = teacher(inputs)[2]
                loss = loss + settings.lwf_lambda * nn.functional.mse_loss(probability, old_probability)
            loss.backward()
            optimizer.step()
        if checkpoint_training is not None:
            checkpoint_training({
                "epoch": epoch + 1, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "generator": generator.get_state(),
                "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            })
    return len(values)


def _stable_uncertainty_indices(scores: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    shuffled = rng.permutation(len(scores))
    order = shuffled[np.argsort(np.abs(scores[shuffled] - 0.5), kind="stable")]
    return order[:count]


def _mask(values: np.ndarray, *, low: float, high: float, device: torch.device) -> torch.Tensor:
    return torch.nn.Parameter(torch.rand(len(values), device=device) * (high - low) + low)


def strategic_masks(
    control: np.ndarray,
    treatment: np.ndarray,
    *,
    settings: TrainingSettings,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce the released 10-bin strategic mask objectives on model scores."""
    if len(control) == 0 or len(treatment) == 0:
        return np.ones(len(control)), np.ones(len(treatment))
    control_tensor = _as_tensor(control, device)
    treatment_tensor = _as_tensor(treatment, device)
    edges = torch.linspace(0.0, 1.0, settings.mask_bins + 1, device=device)

    old = _mask(control, low=0.5, high=1.0, device=device)
    optimizer = torch.optim.SGD([old], lr=settings.old_mask_learning_rate)
    target_hist = torch.histc(treatment_tensor, bins=settings.mask_bins, min=0.0, max=1.0)
    target_distribution = target_hist / target_hist.sum().clamp_min(1.0)
    for _ in range(settings.mask_steps):
        with torch.no_grad():
            old.clamp_(1e-4, 1 - 1e-4)
        observed = []
        for index in range(settings.mask_bins):
            in_bin = (control_tensor >= edges[index]) & (control_tensor < edges[index + 1])
            observed.append((old * in_bin.float()).sum() / old.sum().clamp_min(1e-8))
        observed_distribution = torch.stack(observed)
        observed_distribution = observed_distribution / observed_distribution.sum().clamp_min(1e-8)
        optimizer.zero_grad()
        loss = nn.functional.kl_div(observed_distribution.clamp_min(1e-10).log(), target_distribution, reduction="sum")
        loss.backward()
        optimizer.step()

    new = _mask(treatment, low=0.0, high=0.5, device=device)
    optimizer = torch.optim.SGD([new], lr=settings.new_mask_learning_rate)
    for _ in range(settings.mask_steps):
        with torch.no_grad():
            new.clamp_(1e-4, 1 - 1e-4)
        combined = []
        for index in range(settings.mask_bins):
            old_bin = (control_tensor >= edges[index]) & (control_tensor < edges[index + 1])
            new_bin = (treatment_tensor >= edges[index]) & (treatment_tensor < edges[index + 1])
            combined.append(
                ((old * old_bin.float()).sum() + (new * new_bin.float()).sum())
                / (old.sum() + new.sum()).clamp_min(1e-8)
            )
        combined_distribution = torch.stack(combined)
        combined_distribution = combined_distribution / combined_distribution.sum().clamp_min(1e-8)
        optimizer.zero_grad()
        loss = nn.functional.kl_div(combined_distribution.clamp_min(1e-10).log(), target_distribution, reduction="sum")
        loss.backward()
        optimizer.step()
    return old.detach().cpu().numpy(), new.detach().cpu().numpy()


class ChronologicalMethod:
    def __init__(
        self,
        *,
        method: str,
        input_dim: int,
        settings: TrainingSettings,
        seed: int,
        memory_capacity: int,
        device: str = "cpu",
    ) -> None:
        self.method = method
        self.settings = settings
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.model = SSFCompatibleAutoencoderClassifier(input_dim).to(self.device)
        self.memory_capacity = memory_capacity
        self.memory: FixedMemory | None = None
        self.resume_training: dict | None = None
        self.checkpoint_training: Callable[[dict], None] | None = None
        self._ssf_masks: tuple[np.ndarray, np.ndarray, bool] | None = None
        self.contrastive_loss = ssf_info_nce_loss

    def fit_bootstrap(self, values: np.ndarray, labels: np.ndarray, *, memory_indices: np.ndarray | None = None) -> int:
        trained = train_classifier(
            self.model, values, labels, epochs=self.settings.bootstrap_epochs,
            settings=self.settings, device=self.device, rng=self.rng,
            resume_training=self.resume_training, checkpoint_training=self.checkpoint_training,
            contrastive_loss=self.contrastive_loss,
        )
        if self.method != "static":
            memory_values, memory_labels = (values, labels) if memory_indices is None else (values[memory_indices], labels[memory_indices])
            self.memory = FixedMemory(memory_values, memory_labels, self.memory_capacity)
        return trained

    def score(self, values: np.ndarray) -> np.ndarray:
        return score_model(self.model, values, batch_size=self.settings.batch_size, device=self.device)

    def select(self, values: np.ndarray, scores: np.ndarray, allowance: int) -> np.ndarray:
        if self.method == "static" or allowance == 0:
            return np.empty(0, dtype=np.int64)
        original = _stable_uncertainty_indices(scores, allowance, self.rng)
        if self.method == "ssf":
            self._ssf_masks = self._make_ssf_masks(values, scores)
            _, new_mask, _ = self._ssf_masks
            return self._ssf_selection(new_mask, original, allowance)
        return original

    def _make_ssf_masks(self, values: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        assert self.memory is not None
        control_scores = self.score(self.memory.values)
        drift = len(values) >= 20_000 and ks_2samp(control_scores, scores).pvalue < self.settings.drift_p_value
        old, new = strategic_masks(control_scores, scores, settings=self.settings, device=self.device)
        return old, new, bool(drift)

    def _pseudo_indices(self, new_mask: np.ndarray, selected: np.ndarray, count: int) -> np.ndarray:
        candidates = np.setdiff1d(np.arange(len(new_mask)), selected, assume_unique=False)
        return candidates[np.argsort(new_mask[candidates], kind="stable")[::-1]][:count]

    def update_after_arrivals(
        self, *, chunk_id: str, values: np.ndarray, scores: np.ndarray, selected: np.ndarray, labels: np.ndarray
    ) -> UpdateRecord:
        if self.method == "static":
            return UpdateRecord(chunk_id, self.method, None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0)
        if self.method == "experience_replay":
            return self._replay_update(chunk_id, values, selected, labels)
        return self._ssf_update(chunk_id, values, scores, selected, labels)

    def _replay_update(
        self, chunk_id: str, values: np.ndarray, selected: np.ndarray, labels: np.ndarray
    ) -> UpdateRecord:
        assert self.memory is not None
        start = time.perf_counter()
        manual_values, manual_labels = values[selected], labels
        replay_indices = self.memory.sample_indices(self.settings.replay_sample_size, self.rng)
        train_values = np.concatenate([self.memory.values[replay_indices], manual_values])
        train_labels = np.concatenate([self.memory.labels[replay_indices], manual_labels])
        trained = train_classifier(
            self.model, train_values, train_labels, epochs=self.settings.update_epochs,
            settings=self.settings, device=self.device, rng=self.rng,
            new_mask=np.concatenate([np.zeros(len(replay_indices)), np.ones(len(selected))]),
            contrastive_loss=self.contrastive_loss,
        )
        self.memory.remove(self.memory.fifo_indices(len(selected)))
        self.memory.add(manual_values, manual_labels, "manual")
        return UpdateRecord(
            chunk_id, self.method, None, len(selected), 0, training_examples=trained,
            update_seconds=time.perf_counter() - start, **self.memory.composition(),
        )

    def _ssf_update(
        self, chunk_id: str, values: np.ndarray, scores: np.ndarray, selected: np.ndarray, labels: np.ndarray
    ) -> UpdateRecord:
        assert self.memory is not None
        start = time.perf_counter()
        if self._ssf_masks is None:
            old_mask, new_mask, drift = self._make_ssf_masks(values, scores)
        else:
            old_mask, new_mask, drift = self._ssf_masks
            self._ssf_masks = None
        manual_values, manual_labels = values[selected], labels
        if drift:
            remove = np.flatnonzero(old_mask < 0.5)
            if len(remove) < len(selected):
                remaining = np.setdiff1d(np.arange(len(old_mask)), remove, assume_unique=True)
                extra = remaining[np.argsort(old_mask[remaining], kind="stable")[: len(selected) - len(remove)]]
                remove = np.concatenate([remove, extra])
        else:
            remove = self._remove_without_drift(old_mask, len(selected))
        self.memory.remove(remove)
        self.memory.add(manual_values, manual_labels, "manual", is_new=True)

        pseudo_count = 0
        available_slots = self.memory.capacity - len(self.memory.values)
        if available_slots:
            pseudo_indices = self._pseudo_indices(new_mask, selected, available_slots)
            pseudo_labels = (scores[pseudo_indices] >= self.settings.threshold).astype(np.int64)
            self.memory.add(values[pseudo_indices], pseudo_labels, "pseudo")
            pseudo_count = len(pseudo_indices)
        teacher = None if drift else copy.deepcopy(self.model).to(self.device)
        trained = train_classifier(
            self.model, self.memory.values, self.memory.labels, epochs=self.settings.update_epochs,
            settings=self.settings, device=self.device, rng=self.rng, teacher=teacher, new_mask=self.memory.new_mask,
            resume_training=self.resume_training, checkpoint_training=self.checkpoint_training,
            contrastive_loss=self.contrastive_loss,
        )
        self.memory.mark_all_old()
        return UpdateRecord(
            chunk_id, self.method, bool(drift), len(selected), pseudo_count,
            training_examples=trained, update_seconds=time.perf_counter() - start,
            **self.memory.composition(),
        )

    def _ssf_selection(self, mask: np.ndarray, original: np.ndarray, count: int) -> np.ndarray:
        if count == 0:
            return original
        representative = np.flatnonzero(mask >= 0.5)
        ranked = representative[np.argsort(mask[representative], kind="stable")[::-1]]
        if len(ranked) < count:
            remaining = np.setdiff1d(np.arange(len(mask)), ranked, assume_unique=False)
            ranked = np.concatenate([ranked, self.rng.permutation(remaining)[: count - len(ranked)]])
        return ranked[:count]

    def _remove_without_drift(self, mask: np.ndarray, count: int) -> np.ndarray:
        if count == 0:
            return np.empty(0, dtype=np.int64)
        non_representative = np.flatnonzero(mask < 0.5)
        if len(non_representative) >= count:
            return self.rng.permutation(non_representative)[:count]
        representative = np.flatnonzero(mask >= 0.5)
        extra = representative[np.argsort(mask[representative], kind="stable")[: count - len(non_representative)]]
        return np.concatenate([non_representative, extra])
