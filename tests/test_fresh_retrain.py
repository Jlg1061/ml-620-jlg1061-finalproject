import numpy as np
import pandas as pd
import pytest
import torch

from src import cicids_runner as runner
from src.continual import TrainingSettings
from src.fresh_retrain import FreshRetrainMethod
from src.paired_retrain_run import PairedSelections


class TinyStream:
    def __init__(self, root):
        self.root, self.chunk_size = root, 8
        self.feature_columns = [f'f{i}' for i in range(4)]
        for day, _ in runner.DAY_FILES:
            (root / f'{day}.csv').write_text('test', encoding='utf-8')
        rng = np.random.default_rng(7)
        self.chunks = [runner.RawChunk(f'chunk-{i}', 'test.csv', np.arange(8),
            pd.DataFrame(rng.normal(size=(8, 4)), columns=self.feature_columns), np.array([0, 1] * 4))
            for i in range(3)]

    def bootstrap(self):
        return self.chunks[0]

    def iter_evaluation(self):
        yield from self.chunks[1:]


def test_fresh_update_does_not_depend_on_previous_model_weights():
    settings = TrainingSettings(batch_size=4, bootstrap_epochs=0, update_epochs=1)
    models = [FreshRetrainMethod(method='fresh_retrain', input_dim=4, settings=settings, seed=42,
                                 memory_capacity=4) for _ in range(2)]
    memory = np.arange(16, dtype=np.float32).reshape(4, 4) / 10
    for model in models:
        model.fit_bootstrap(memory, np.array([0, 1, 0, 1]))
    with torch.no_grad():
        for parameter in models[1].model.parameters():
            parameter.add_(123)
    values = np.ones((4, 4), dtype=np.float32)
    for model in models:
        model.update_after_arrivals(chunk_id='x', values=values, scores=np.zeros(4),
                                    selected=np.array([1]), labels=np.array([1]))
    for name, value in models[0].model.state_dict().items():
        torch.testing.assert_close(value, models[1].model.state_dict()[name], rtol=0, atol=0)


def test_paired_selector_checks_identity_and_budget(tmp_path):
    entries = {'x': {'source_file': np.array(['day.csv', 'day.csv']),
                     'positions': np.array([3, 1]), 'original_rows': np.array([103, 101])}}
    selector = PairedSelections(entries, tmp_path, tmp_path, verify_bootstrap=False)
    np.testing.assert_array_equal(selector('x', 'day.csv', np.arange(100, 105), 2), [3, 1])
    with pytest.raises(ValueError, match='identity/budget'):
        selector('x', 'day.csv', np.arange(100, 105), 1)
    with pytest.raises(ValueError, match='identity/budget'):
        selector('x', 'other.csv', np.arange(100, 105), 2)
    with pytest.raises(ValueError, match='identity/budget'):
        selector('x', 'day.csv', np.arange(101, 106), 2)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))])
@pytest.mark.parametrize('stage', ['bootstrap', 'chunk-1'])
def test_fresh_retrain_resume_matches_uninterrupted(tmp_path, monkeypatch, device, stage):
    data = TinyStream(tmp_path)
    settings = TrainingSettings(batch_size=4, bootstrap_epochs=2, update_epochs=2)
    entries = {f'chunk-{i}': {'source_file': np.array(['test.csv', 'test.csv']),
               'positions': np.array([0, 3]), 'original_rows': np.array([0, 3])} for i in (1, 2)}
    selected = PairedSelections(entries, tmp_path, tmp_path, verify_bootstrap=False)
    options = dict(data=data, method_name='fresh_retrain', budget_rate=.25, seed=42, settings=settings,
                   checkpoint=True, device=device, memory_sample_size=6, method_factory=FreshRetrainMethod,
                   backend_signature={'name': 'test-fresh-retrain'}, selection_provider=selected)
    complete, interrupted = tmp_path / 'complete', tmp_path / 'interrupted'
    complete.mkdir()
    interrupted.mkdir()
    runner.run_chronological(output_dir=complete, **options)
    original = runner._atomic_torch_save

    def stop(path, value):
        original(path, value)
        if path.name == 'training-checkpoint.pt' and value['stage'] == stage and value['state']['epoch'] == 1:
            raise RuntimeError('simulated interruption')

    monkeypatch.setattr(runner, '_atomic_torch_save', stop)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        runner.run_chronological(output_dir=interrupted, **options)
    monkeypatch.setattr(runner, '_atomic_torch_save', original)
    runner.run_chronological(output_dir=interrupted, resume=True, **options)
    for name in ('chunk-1.csv', 'chunk-2.csv'):
        for folder in ('predictions', 'selected'):
            pd.testing.assert_frame_equal(pd.read_csv(complete / folder / name), pd.read_csv(interrupted / folder / name))
    assert (complete / 'label_usage.jsonl').read_text() == (interrupted / 'label_usage.jsonl').read_text()
    a = torch.load(complete / 'checkpoint.pt', weights_only=False)
    b = torch.load(interrupted / 'checkpoint.pt', weights_only=False)
    for name in a['model']:
        torch.testing.assert_close(a['model'][name], b['model'][name], rtol=0, atol=0)
    np.testing.assert_array_equal(a['memory'].values, b['memory'].values)
    np.testing.assert_array_equal(a['memory'].labels, b['memory'].labels)
