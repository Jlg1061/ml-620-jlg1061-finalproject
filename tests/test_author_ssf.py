from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src import cicids_runner as runner
from src.author_ssf import author_method_factory, backend_signature, load_author_components
from src.continual import TrainingSettings
from src.continual import ChronologicalMethod


@pytest.fixture
def author():
    path = Path("third_party/ssf-audit")
    if not (path / "utils.py").is_file() or not (path / "ssf.py").is_file():
        pytest.skip("verified author files are not installed")
    return load_author_components(path)


def test_author_source_hash_is_required(tmp_path):
    (tmp_path / "utils.py").write_text("not the author's code")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_author_components(tmp_path)


def test_author_model_loss_and_label_alignment(author, monkeypatch):
    settings = TrainingSettings(batch_size=4, bootstrap_epochs=0, update_epochs=0, mask_steps=1)
    model = author_method_factory(author)(method="ssf", input_dim=4, settings=settings, seed=7, memory_capacity=4)
    assert isinstance(model.model, author.AE_classifier)
    features = torch.tensor([[1., 2., 3., 4.], [2., 0., 1., 3.], [4., 1., 2., 0.], [1., 0., 0., 1.]])
    labels = torch.tensor([0, 0, 0, 1])
    incoming = torch.tensor([1., 0., 0., 0.])
    reference = (author.InfoNCELoss(torch.device("cpu"), .02)(features, labels) * (1 + 59 * incoming[labels == 0])).mean()
    actual = model._author_loss(features, labels, temperature=.02, new_sample_mask=incoming, new_sample_weight=60)
    torch.testing.assert_close(actual, reference)
    model.fit_bootstrap(np.zeros((4, 4), dtype=np.float32), np.zeros(4, dtype=np.int64))
    monkeypatch.setattr(author, "detect_drift", lambda *args: False)
    monkeypatch.setattr(author, "optimize_old_mask", lambda *args, **kwargs: torch.ones(4))
    monkeypatch.setattr(author, "optimize_new_mask", lambda *args, **kwargs: torch.tensor([.1, .2, .9, .8]))
    values = np.arange(16, dtype=np.float32).reshape(4, 4)
    selected = model.select(values, np.full(4, .5), 2)
    released_labels = np.array([1, 0, 1, 0])[selected]
    update = model.update_after_arrivals(chunk_id="x", values=values, scores=np.full(4, .5), selected=selected, labels=released_labels)
    np.testing.assert_array_equal(model.memory.values[-2:], values[selected])
    np.testing.assert_array_equal(model.memory.labels[-2:], released_labels)
    assert update.mask_backend == "author"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_author_and_baseline_start_with_identical_model_parameters(author, device):
    settings = TrainingSettings(batch_size=4, bootstrap_epochs=1, update_epochs=0)
    baseline = ChronologicalMethod(method="static", input_dim=82, settings=settings, seed=42, memory_capacity=5, device=device)
    adapted = author_method_factory(author)(method="ssf", input_dim=82, settings=settings, seed=42, memory_capacity=5, device=device)
    for name, tensor in baseline.model.state_dict().items():
        torch.testing.assert_close(tensor, adapted.model.state_dict()[name], rtol=0, atol=0)
    values = np.random.default_rng(5).normal(size=(5, 82)).astype(np.float32)
    labels = np.array([0, 1, 0, 0, 1])
    baseline.fit_bootstrap(values, labels)
    adapted.fit_bootstrap(values, labels)
    for name, tensor in baseline.model.state_dict().items():
        torch.testing.assert_close(tensor, adapted.model.state_dict()[name], rtol=1e-6, atol=1e-7)


def test_nonfinite_author_masks_use_recorded_fallback(author, monkeypatch):
    settings = TrainingSettings(batch_size=4, bootstrap_epochs=0, update_epochs=0, mask_steps=1)
    model = author_method_factory(author)(method="ssf", input_dim=4, settings=settings, seed=3, memory_capacity=4)
    model.fit_bootstrap(np.zeros((4, 4), dtype=np.float32), np.zeros(4, dtype=np.int64))
    monkeypatch.setattr(author, "detect_drift", lambda *args: False)
    monkeypatch.setattr(author, "optimize_old_mask", lambda *args, **kwargs: torch.full((4,), float("nan")))
    values = np.ones((4, 4), dtype=np.float32)
    scores = np.full(4, .1)
    selected = model.select(values, scores, 1)
    update = model.update_after_arrivals(chunk_id="x", values=values, scores=scores, selected=selected, labels=np.array([1]))
    assert update.mask_backend == "stable_fallback"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_author_backend_resumes_training_epoch(author, tmp_path, monkeypatch, device):
    class TinyStream:
        root = tmp_path
        chunk_size = 8
        feature_columns = [f"f{i}" for i in range(4)]

        def __init__(self):
            for day, _ in runner.DAY_FILES:
                (self.root / f"{day}.csv").write_text("test", encoding="utf-8")
            rng = np.random.default_rng(12)
            self.chunks = [runner.RawChunk(f"chunk-{i}", "test", np.arange(8),
                pd.DataFrame(rng.normal(size=(8, 4)), columns=self.feature_columns), np.array([0, 1] * 4))
                for i in range(3)]

        def bootstrap(self):
            return self.chunks[0]

        def iter_evaluation(self):
            yield from self.chunks[1:]

    data = TinyStream()
    settings = TrainingSettings(batch_size=4, bootstrap_epochs=1, update_epochs=2, mask_steps=1)
    options = dict(data=data, method_name="ssf", budget_rate=.25, seed=42, settings=settings, checkpoint=True,
                   device=device, method_factory=author_method_factory(author), backend_signature=backend_signature())
    completed, interrupted = tmp_path / "complete", tmp_path / "interrupted"
    completed.mkdir()
    interrupted.mkdir()
    runner.run_chronological(output_dir=completed, **options)
    original = runner._atomic_torch_save

    def interrupt(path, value):
        original(path, value)
        if path.name == "training-checkpoint.pt" and value["stage"] == "chunk-1" and value["state"]["epoch"] == 1:
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(runner, "_atomic_torch_save", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        runner.run_chronological(output_dir=interrupted, **options)
    monkeypatch.setattr(runner, "_atomic_torch_save", original)
    runner.run_chronological(output_dir=interrupted, resume=True, **options)
    for name in ("chunk-1.csv", "chunk-2.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(completed / "predictions" / name), pd.read_csv(interrupted / "predictions" / name))
        pd.testing.assert_frame_equal(pd.read_csv(completed / "selected" / name), pd.read_csv(interrupted / "selected" / name))
    a = torch.load(completed / "checkpoint.pt", weights_only=False)
    b = torch.load(interrupted / "checkpoint.pt", weights_only=False)
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    np.testing.assert_array_equal(a["memory"].values, b["memory"].values)
    np.testing.assert_array_equal(a["memory"].labels, b["memory"].labels)
    incompatible = {**options, "backend_signature": {"name": "different-backend"}}
    with pytest.raises(ValueError, match="checkpoint does not match"):
        runner.run_chronological(output_dir=interrupted, resume=True, **incompatible)
