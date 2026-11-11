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


def test_weighted_contrastive_loss_matches_author_column_weighting() -> None:
    # Reference values were checked against the authors' pinned InfoNCELoss
    # and their training-loop weighting on this deterministic batch.
    generator = torch.Generator().manual_seed(43)
    features = torch.randn(5, 4, generator=generator, requires_grad=True)
    labels = torch.tensor([0, 0, 0, 1, 1])
    incoming = torch.tensor([1, 0, 0, 0, 0], dtype=torch.float32)
    loss = ssf_info_nce_loss(features, labels, temperature=0.02,
                             new_sample_mask=incoming, new_sample_weight=60)
    assert loss.item() == pytest.approx(4.857609748840332, rel=1e-6)


def test_single_normal_with_attacks_contributes_to_contrastive_loss() -> None:
    generator = torch.Generator().manual_seed(43)
    features = torch.randn(3, 4, generator=generator)
    labels = torch.tensor([0, 1, 1])
    assert ssf_info_nce_loss(features, labels, temperature=0.02).item() == pytest.approx(0.2412889003753662, rel=1e-6)
