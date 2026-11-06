"""The common CICIDS2017 backbone, derived from the authors' UNSW model shape."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as functional


class SSFCompatibleAutoencoderClassifier(nn.Module):
    """Authors' UNSW-style encoder/decoder/sigmoid-classifier for any input width.

    The original code chooses the nearest power of two to the input width and
    uses half and quarter widths in the hidden layers.  CICIDS2017 has 82
    retained inputs, therefore this instance is ``82 -> 32 -> 16 -> 32 ->
    82 -> 1``.  The output is a probability and uses the authors' 0.5 cutoff.
    """

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        if input_dim < 2:
            raise ValueError("input_dim must be at least two")
        nearest_power = 2 ** round(math.log2(input_dim))
        middle = nearest_power // 2
        latent = nearest_power // 4
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, middle),
            nn.ReLU(),
            nn.Linear(middle, latent),
        )
        self.decoder = nn.Sequential(
            nn.ReLU(),
            nn.Linear(latent, middle),
            nn.ReLU(),
            nn.Linear(middle, input_dim),
        )
        self.classifier = nn.Sequential(nn.ReLU(), nn.Linear(input_dim, 1), nn.Sigmoid())

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = self.encoder(values)
        reconstruction = self.decoder(latent)
        probability = self.classifier(reconstruction)
        return latent, reconstruction, probability


def ssf_info_nce_loss(
    reconstruction: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 0.02,
    new_sample_mask: torch.Tensor | None = None,
    new_sample_weight: float = 1.0,
) -> torch.Tensor:
    """The authors' normal-anchor supervised contrastive objective.

    Unlike a generic contrastive loss, the released SSF code builds anchors
    only from normal samples.  Empty or singleton normal subsets contribute a
    differentiable zero, which makes small smoke batches well-defined without
    changing normal-sized-batch behavior.
    """

    normalized = functional.normalize(reconstruction, p=2, dim=1)
    labels = labels.reshape(-1, 1)
    normal = labels.squeeze(1) == 0
    if int(normal.sum()) < 2:
        return reconstruction.sum() * 0.0
    similarities = normalized @ normalized.T / temperature
    diagonal = torch.eye(len(labels), device=labels.device)
    logits_without_self = similarities * (1 - diagonal)
    normal_logits = logits_without_self[normal]
    normal_to_normal = normal_logits[:, normal]
    normal_to_attack = normal_logits[:, ~normal]
    # This deliberately retains the authors' zeroed diagonal inside the
    # denominator and mean: it is part of their released implementation.
    denominator = torch.exp(normal_to_normal) + torch.exp(normal_to_attack).sum(
        dim=1, keepdim=True
    )
    per_anchor = -(normal_to_normal - torch.log(denominator)).mean(dim=1) * temperature
    if new_sample_mask is not None:
        normal_weights = 1 + (new_sample_weight - 1) * new_sample_mask[normal].float()
        return (per_anchor * normal_weights).mean()
    return per_anchor.mean()
