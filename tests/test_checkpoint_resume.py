import numpy as np
import pandas as pd
import pytest
import torch

from src import cicids_runner as runner
from src.continual import ChronologicalMethod, TrainingSettings


class TinyStream:
    def __init__(self, root):
        self.root = root
        self.chunk_size = 8
        self.feature_columns = [f"f{i}" for i in range(4)]
        for day, _ in runner.DAY_FILES:
            (root / f"{day}.csv").write_text("test", encoding="utf-8")
        rng = np.random.default_rng(12)
        self.chunks = [runner.RawChunk(f"chunk-{i}", "test", np.arange(8),
                       pd.DataFrame(rng.normal(size=(8, 4)), columns=self.feature_columns),
                       np.array([0, 1] * 4)) for i in range(3)]

    def bootstrap(self):
        return self.chunks[0]

    def iter_evaluation(self):
        yield from self.chunks[1:]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("stage", ["bootstrap", "chunk-1"])
def test_resume_epoch_matches_uninterrupted_ssf(tmp_path, monkeypatch, device, stage):
    data = TinyStream(tmp_path)
    settings = TrainingSettings(batch_size=4, bootstrap_epochs=2, update_epochs=2, mask_steps=1)
    options = dict(data=data, method_name="ssf", budget_rate=0.25, seed=42, settings=settings, checkpoint=True, device=device)
    complete = tmp_path / "complete"
    interrupted = tmp_path / "interrupted"
    complete.mkdir()
    interrupted.mkdir()
    runner.run_chronological(output_dir=complete, **options)
    original = runner._atomic_torch_save

    def stop_after_epoch(path, value):
        original(path, value)
        if path.name == "training-checkpoint.pt" and value["stage"] == stage and value["state"]["epoch"] == 1:
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(runner, "_atomic_torch_save", stop_after_epoch)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        runner.run_chronological(output_dir=interrupted, **options)
    monkeypatch.setattr(runner, "_atomic_torch_save", original)
    runner.run_chronological(output_dir=interrupted, resume=True, **options)
    for name in ("chunk-1.csv", "chunk-2.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(complete / "predictions" / name),
                                      pd.read_csv(interrupted / "predictions" / name))
    assert (complete / "label_usage.jsonl").read_text() == (interrupted / "label_usage.jsonl").read_text()
    a = torch.load(complete / "checkpoint.pt", weights_only=False)
    b = torch.load(interrupted / "checkpoint.pt", weights_only=False)
    for key in a["model"]:
        assert torch.equal(a["model"][key], b["model"][key])
    np.testing.assert_array_equal(a["memory"].labels, b["memory"].labels)
    np.testing.assert_array_equal(a["memory"].values, b["memory"].values)


def test_ssf_update_uses_the_indices_whose_labels_were_requested(monkeypatch):
    settings = TrainingSettings(batch_size=4, bootstrap_epochs=0, update_epochs=0, mask_steps=1)
    method = ChronologicalMethod(method="ssf", input_dim=4, settings=settings, seed=1, memory_capacity=4)
    method.fit_bootstrap(np.zeros((4, 4), dtype=np.float32), np.zeros(4, dtype=np.int64))
    monkeypatch.setattr("src.continual.strategic_masks", lambda *args, **kwargs: (np.ones(4), np.array([0.1, 0.2, 0.9, 0.8])))
    values = np.arange(16, dtype=np.float32).reshape(4, 4)
    selected = method.select(values, np.array([0.5, 0.5, 0.5, 0.5]), 2)
    labels = np.array([1, 0, 1, 0])[selected]
    method.update_after_arrivals(chunk_id="x", values=values, scores=np.full(4, 0.5), selected=selected, labels=labels)
    np.testing.assert_array_equal(method.memory.values[-2:], values[selected])
    np.testing.assert_array_equal(method.memory.labels[-2:], labels)
