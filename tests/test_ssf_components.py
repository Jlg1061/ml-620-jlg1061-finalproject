import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.continual import FixedMemory, TrainingSettings, strategic_masks
from src.models import SSFCompatibleAutoencoderClassifier, ssf_info_nce_loss


def test_ssf_compatible_backbone_and_score_only_masks() -> None:
    model = SSFCompatibleAutoencoderClassifier(82)
    values = torch.randn(8, 82)
    _, reconstruction, probability = model(values)
    assert reconstruction.shape == (8, 82)
    assert probability.shape == (8, 1)
    assert torch.isfinite(ssf_info_nce_loss(reconstruction, torch.tensor([0, 0, 1, 1, 0, 1, 0, 1])))

    old, new = strategic_masks(
        np.array([0.1, 0.2, 0.4, 0.7]),
        np.array([0.2, 0.3, 0.6, 0.9]),
        settings=TrainingSettings(mask_steps=1),
        device=torch.device("cpu"),
    )
    assert old.shape == (4,)
    assert new.shape == (4,)


def test_memory_capacity_and_new_manual_marker() -> None:
    memory = FixedMemory(np.zeros((3, 2)), np.array([0, 1, 0]), capacity=3)
    memory.remove(memory.fifo_indices(1))
    memory.add(np.ones((1, 2)), np.array([1]), "manual", is_new=True)
    assert memory.composition()["memory_size"] == 3
    assert memory.new_mask.sum() == 1
    memory.mark_all_old()
    assert memory.new_mask.sum() == 0
