"""Integration draft for the inspected MassSpecGym API (not integration-tested).

Requires MassSpecGym and its dependencies on the target machine. Instantiate the
official RetrievalDataset with candidates_pth='bonus', SpecTokenizer(n_peaks=60)
and MolFingerprinter(fp_size=4096). Preserve the official splits and evaluator.
Training currently consumes every supplied candidate; optional sampling belongs
in the training collator, and must never modify validation/test candidate sets.
"""

from dataclasses import asdict

import torch
from massspecgym.models.retrieval.base import RetrievalMassSpecGymModel

from recursive_retriever import ModelConfig, RecursiveRetriever, deep_supervision_loss, pack_candidates


class RecursiveMassSpecGymModel(RetrievalMassSpecGymModel):
    def __init__(self, model_config=None, lr=1e-4, weight_decay=0.01, **kwargs):
        super().__init__(lr=lr, weight_decay=weight_decay, **kwargs)
        config = ModelConfig(**(model_config or {}))
        self.save_hyperparameters({"model_config": asdict(config)})
        self.network = RecursiveRetriever(config)

    def configure_optimizers(self):
        # The upstream default is Adam; the registered project uses AdamW.
        # The wall-time scheduler and checkpoint/timer callbacks belong in the
        # training harness, which is not included in this integration draft.
        return torch.optim.AdamW(
            self.parameters(), lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay, betas=(0.9, 0.999),
        )

    def step(self, batch, stage=None):
        candidates, valid = pack_candidates(batch["candidates_mol"], batch["batch_ptr"])
        labels, label_valid = pack_candidates(batch["labels"].bool(), batch["batch_ptr"])
        if not bool((valid == label_valid).all()):
            raise ValueError("Candidate and label masks differ")
        peak_valid = batch["spec"][..., 0] > 0
        logits = self.network(batch["spec"], candidates, peak_valid, valid)
        return {"loss": deep_supervision_loss(logits, labels), "scores": logits[-1][valid]}
