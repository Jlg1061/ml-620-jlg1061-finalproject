"""Use pinned authors' SSF components in the chronological controller.

The external author files are intentionally not redistributed by this project.
Selection and memory updates remain in our controller so hidden chunk labels
are released only for the selected indices.
"""

from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.continual import ChronologicalMethod, strategic_masks


AUTHOR_REVISION = "3f0678dc57aa0941840677875917ab6dcb3be8f0"
AUTHOR_HASHES = {
    "utils.py": "c07363f6af246d7e8abc3ab11ec870d9abe1f3b921800c50b24b8891b92b9bd0",
    "ssf.py": "299f6dd6fe434ce95ce047d2d612a189bb56ac226455d8b771b576ae5e0df0a5",
}


def load_author_components(directory: Path):
    """Verify exact source bytes before executing the unmodified utility file."""
    for name, expected in AUTHOR_HASHES.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"missing pinned author source: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"author source hash mismatch: {path}")
    spec = importlib.util.spec_from_file_location("ssf_author_utils", directory / "utils.py")
    if spec is None or spec.loader is None:
        raise ImportError("cannot load author utilities")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def backend_signature() -> dict:
    """Identify both the pinned upstream source and the wrapper at checkpoint time."""
    wrapper_paths = (Path("src/author_ssf.py"), Path("src/author_ssf_run.py"))
    return {
        "name": "author-components-chronological-v1",
        "revision": AUTHOR_REVISION,
        "author_sha256": AUTHOR_HASHES,
        "wrapper_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in wrapper_paths},
        "mask_fallback": "stable-local-if-author-nonfinite",
    }


def author_method_factory(author):
    """Bind the verified author module without changing the other methods."""

    class AuthorSSFMethod(ChronologicalMethod):
        def __init__(self, *, method, input_dim, settings, seed, memory_capacity, device="cpu"):
            if method != "ssf":
                raise ValueError("author-components backend supports SSF only")
            super().__init__(method=method, input_dim=input_dim, settings=settings,
                             seed=seed, memory_capacity=memory_capacity, device=device)
            torch.manual_seed(seed)
            self.model = author.AE_classifier(input_dim).to(self.device)
            self.contrastive_loss = self._author_loss
            self._mask_backend = None

        def _author_loss(self, reconstruction, labels, *, temperature, new_sample_mask, new_sample_weight):
            # The original loss returns an empty matrix when there are no normal
            # flows; use zero instead of an undefined mean for this edge case.
            if not torch.any(labels == 0):
                return reconstruction.sum() * 0.0
            matrix = author.InfoNCELoss(self.device, temperature)(reconstruction, labels)
            weights = 1 + (new_sample_weight - 1) * new_sample_mask[labels == 0].float()
            return (matrix * weights).mean()

        def _make_ssf_masks(self, values, scores):
            assert self.memory is not None
            control = self.score(self.memory.values)
            new_tensor = torch.as_tensor(scores, dtype=torch.float32)
            old_tensor = torch.as_tensor(control, dtype=torch.float32)
            drift = bool(author.detect_drift(new_tensor, old_tensor, 20_000, self.settings.drift_p_value))
            cpu_state = torch.get_rng_state()
            cuda_state = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
            old = author.optimize_old_mask(control, scores, self.device, initialization="0.5-1",
                                           num_bins=self.settings.mask_bins, lr=self.settings.old_mask_learning_rate,
                                           steps=self.settings.mask_steps)
            new = None
            if torch.isfinite(old).all():
                new = author.optimize_new_mask(control, scores, old, self.device, initialization="0-0.5",
                                               num_bins=self.settings.mask_bins, lr=self.settings.new_mask_learning_rate,
                                               steps=self.settings.mask_steps)
            if new is not None and torch.isfinite(new).all():
                self._mask_backend = "author"
                return old.detach().cpu().numpy(), new.detach().cpu().numpy(), drift
            # Restore the pre-mask RNG state before the numerically stable
            # fallback, so it starts from the same initial random masks.
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, self.device)
            self._mask_backend = "stable_fallback"
            old_mask, new_mask = strategic_masks(control, scores, settings=self.settings, device=self.device)
            if not np.isfinite(old_mask).all() or not np.isfinite(new_mask).all():
                raise FloatingPointError("both author and fallback masks are non-finite")
            return old_mask, new_mask, drift

        def select(self, values, scores, allowance):
            self._ssf_masks = self._make_ssf_masks(values, scores)
            _, new_mask, _ = self._ssf_masks
            return self._ssf_selection(new_mask, np.empty(0, dtype=np.int64), allowance)

        def _ssf_selection(self, mask, original, count):
            representative = np.flatnonzero(mask >= 0.5)
            order = torch.argsort(torch.as_tensor(mask[representative]), descending=True).cpu().numpy()
            ranked = representative[order[:count]]
            if len(ranked) < count:
                remaining = np.flatnonzero(mask < 0.5)
                choices = torch.randperm(len(remaining))[:count - len(ranked)].cpu().numpy()
                ranked = np.concatenate([ranked, remaining[choices]])
            return ranked.astype(np.int64)

        def _remove_without_drift(self, mask, count):
            nonrep = np.flatnonzero(mask < 0.5)
            if len(nonrep) >= count:
                return nonrep[torch.randperm(len(nonrep))[:count].cpu().numpy()]
            representative = np.flatnonzero(mask >= 0.5)
            order = torch.argsort(torch.as_tensor(mask[representative])).cpu().numpy()
            return np.concatenate([nonrep, representative[order[:count - len(nonrep)]]])

        def _pseudo_indices(self, new_mask, selected, count):
            candidates = np.setdiff1d(np.arange(len(new_mask)), selected, assume_unique=False)
            representatives = candidates[new_mask[candidates] >= 0.5]
            order = torch.argsort(torch.as_tensor(new_mask[representatives]), descending=True).cpu().numpy()
            ranked = representatives[order[:count]]
            if len(ranked) < count:
                # The released code samples from all incoming flows here and
                # may duplicate manual/representative samples. Keep identities
                # distinct while preserving its random fallback policy.
                remaining = np.setdiff1d(candidates, ranked, assume_unique=False)
                choices = torch.randperm(len(remaining))[:count - len(ranked)].cpu().numpy()
                ranked = np.concatenate([ranked, remaining[choices]])
            return ranked.astype(np.int64)

        def update_after_arrivals(self, **kwargs):
            record = super().update_after_arrivals(**kwargs)
            return replace(record, mask_backend=self._mask_backend)

    return AuthorSSFMethod
