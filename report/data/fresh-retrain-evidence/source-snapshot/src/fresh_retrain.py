"""Train a new detector after each chunk on a fixed-size labeled FIFO buffer."""

from __future__ import annotations

import hashlib
import time

import numpy as np
import torch

from src.continual import ChronologicalMethod, UpdateRecord, train_classifier
from src.models import SSFCompatibleAutoencoderClassifier


class FreshRetrainMethod(ChronologicalMethod):
    """Reinitialize model weights at each update; never use pseudo-labels."""

    def __init__(self, *, method, input_dim, settings, seed, memory_capacity, device="cpu"):
        if method != "fresh_retrain":
            raise ValueError("FreshRetrainMethod only supports fresh_retrain")
        super().__init__(method=method, input_dim=input_dim, settings=settings, seed=seed,
                         memory_capacity=memory_capacity, device=device)
        self.input_dim = input_dim
        self.base_seed = seed

    def update_after_arrivals(self, *, chunk_id, values, scores, selected, labels):
        assert self.memory is not None
        if len(selected) != len(labels):
            raise ValueError("selected rows and released labels must align")
        start = time.perf_counter()
        self.memory.remove(self.memory.fifo_indices(len(selected)))
        self.memory.add(values[selected], labels, "manual", is_new=True)
        material = f"fresh-retrain-v1:{self.base_seed}:{chunk_id}".encode("utf-8")
        training_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31)
        # Construct parameters on CPU with a chunk-specific seed without
        # disturbing the RNG states restored by the checkpoint controller.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(training_seed)
            self.model = SSFCompatibleAutoencoderClassifier(self.input_dim).to(self.device)
        trained = train_classifier(
            self.model, self.memory.values, self.memory.labels, epochs=self.settings.update_epochs,
            settings=self.settings, device=self.device, rng=self.rng, new_mask=self.memory.new_mask,
            resume_training=self.resume_training, checkpoint_training=self.checkpoint_training,
            contrastive_loss=self.contrastive_loss,
        )
        self.memory.mark_all_old()
        return UpdateRecord(chunk_id, self.method, None, len(selected), 0,
                            training_examples=trained, update_seconds=time.perf_counter() - start,
                            training_seed=training_seed, **self.memory.composition())
