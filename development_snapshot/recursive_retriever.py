"""Recurrent, candidate-conditioned spectrum retrieval.

Original implementation; inspired by weight sharing and iterative latent refinement.
This is not a reproduction of TRM. Actual run results are recorded separately.
Inputs contain candidate features, never the identity of the correct candidate.
Only PyTorch is required. Run test_model.py for synthetic correctness checks.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    fingerprint_dim: int = 4096
    width: int = 128
    heads: int = 4
    peak_layers: int = 2
    latent_slots: int = 8
    rounds: int = 4
    dropout: float = 0.1
    tied_weights: bool = True
    answer_feedback: bool = True
    mass_frequencies: int = 16
    mass_frequency_max: float = 1000.0


class CrossAttentionUpdate(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.q_norm = nn.LayerNorm(width)
        self.kv_norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(4 * width, width), nn.Dropout(dropout),
        )

    def forward(self, query: Tensor, memory: Tensor, memory_valid: Tensor) -> Tensor:
        memory = self.kv_norm(memory)
        update, _ = self.attn(
            self.q_norm(query), memory, memory,
            key_padding_mask=~memory_valid, need_weights=False,
        )
        query = query + self.dropout(update)
        return query + self.ffn(query)


class RefinementBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.latent_update = CrossAttentionUpdate(config.width, config.heads, config.dropout)
        self.answer_update = CrossAttentionUpdate(config.width, config.heads, config.dropout)

    def forward(self, peaks, peak_valid, latent, answers, probabilities):
        # One continuous hypothesis token summarises current candidate beliefs.
        hypothesis = (answers * probabilities.unsqueeze(-1)).sum(dim=1, keepdim=True)
        memory = torch.cat((peaks, hypothesis), dim=1)
        memory_valid = torch.cat((peak_valid, torch.ones_like(peak_valid[:, :1])), dim=1)
        latent = self.latent_update(latent, memory, memory_valid)
        memory = torch.cat((peaks, latent), dim=1)
        latent_valid = torch.ones(latent.shape[:2], device=peaks.device, dtype=torch.bool)
        memory_valid = torch.cat((peak_valid, latent_valid), dim=1)
        answers = self.answer_update(answers, memory, memory_valid)
        return latent, answers


class RecursiveRetriever(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        if config.rounds < 1 or config.width % config.heads:
            raise ValueError("rounds must be positive and width divisible by heads")
        self.config = config
        if config.mass_frequencies < 1 or config.mass_frequency_max < 1:
            raise ValueError("Invalid mass-frequency configuration")
        self.register_buffer("frequencies", torch.logspace(0, math.log10(config.mass_frequency_max), config.mass_frequencies))
        self.peak_projection = nn.Linear(3 + 2 * config.mass_frequencies, config.width)
        layer = nn.TransformerEncoderLayer(
            config.width, config.heads, dim_feedforward=4 * config.width,
            dropout=config.dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.peak_encoder = nn.TransformerEncoder(
            layer, config.peak_layers, norm=nn.LayerNorm(config.width), enable_nested_tensor=False
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(config.fingerprint_dim, config.width), nn.GELU(),
            nn.LayerNorm(config.width), nn.Linear(config.width, config.width),
        )
        self.latent_seed = nn.Parameter(torch.randn(config.latent_slots, config.width) * 0.02)
        n_blocks = 1 if config.tied_weights else config.rounds
        self.blocks = nn.ModuleList([RefinementBlock(config) for _ in range(n_blocks)])
        self.score = nn.Sequential(
            nn.LayerNorm(config.width), nn.Linear(config.width, config.width),
            nn.GELU(), nn.Linear(config.width, 1),
        )

    def encode_candidate_bits(self, bit_indices: Tensor, offsets: Tensor, shape) -> Tensor:
        """Exactly equivalent first projection for sparse binary fingerprints.

        Each active bit selects one column of the first linear layer. Summing
        those columns preserves both the dense forward computation and gradients.
        offsets includes the final offset; shape is (batch, padded candidates).
        """
        first = self.candidate_encoder[0]
        encoded = F.embedding_bag(bit_indices, first.weight.T, offsets,
                                 mode="sum", include_last_offset=True)
        encoded = encoded + first.bias
        for layer in self.candidate_encoder[1:]:
            encoded = layer(encoded)
        return encoded.reshape(*shape, self.config.width)

    def forward(
        self, peaks: Tensor, candidates: Tensor, peak_valid: Tensor,
        candidate_valid: Tensor, *, candidate_embeddings: Tensor | None = None,
        prior_logits: Tensor | None = None,
    ) -> Tensor:
        """Return [round, batch, candidate] logits; masked candidates have -inf.

        peaks: [B,N,2], m/z in raw units and intensity normalised to maximum 1
            (the official precursor token may have intensity 1.1).
        candidates: [B,C,F] binary Morgan fingerprints (float tensors).
        Masks: boolean [B,N] and [B,C], True means real data.
        At least one peak and one candidate must exist per query.
        """
        if peaks.ndim != 3 or peaks.shape[-1] != 2 or (candidate_embeddings is None and candidates.ndim != 3):
            raise ValueError("Expected peaks [B,N,2] and candidates [B,C,F]")
        if peak_valid.dtype != torch.bool or candidate_valid.dtype != torch.bool:
            raise TypeError("Validity masks must be boolean")
        candidate_shape = candidates.shape[:2] if candidate_embeddings is None else candidate_embeddings.shape[:2]
        if peaks.shape[:2] != peak_valid.shape or candidate_shape != candidate_valid.shape:
            raise ValueError("Mask and input shapes disagree")
        if not bool(peak_valid.any(1).all()) or not bool(candidate_valid.any(1).all()):
            raise ValueError("Every query needs at least one peak and candidate")
        peaks = peaks.masked_fill(~peak_valid.unsqueeze(-1), 0)
        mz = peaks[..., :1] / 1000.0
        intensity = peaks[..., 1:2].clamp_min(0)
        phase = 2 * math.pi * mz * self.frequencies
        features = torch.cat((mz, intensity, intensity.sqrt(), phase.sin(), phase.cos()), dim=-1)
        encoded_peaks = self.peak_projection(features)
        encoded_peaks = self.peak_encoder(encoded_peaks, src_key_padding_mask=~peak_valid)
        encoded_peaks = encoded_peaks.masked_fill(~peak_valid.unsqueeze(-1), 0)
        if candidate_embeddings is None:
            candidates = candidates.masked_fill(~candidate_valid.unsqueeze(-1), 0)
            candidate_embeddings = self.candidate_encoder(candidates)
        base = candidate_embeddings.masked_fill(~candidate_valid.unsqueeze(-1), 0)
        answers = base
        latent = self.latent_seed.unsqueeze(0).expand(peaks.shape[0], -1, -1)
        uniform = candidate_valid.to(base.dtype) / candidate_valid.sum(1, keepdim=True)
        initial_probabilities = uniform if prior_logits is None else prior_logits.masked_fill(~candidate_valid, -torch.inf).softmax(-1)
        probabilities = initial_probabilities
        logits_by_round = []
        for index in range(self.config.rounds):
            if not self.config.answer_feedback:
                answers, probabilities = base, initial_probabilities
            block = self.blocks[0 if self.config.tied_weights else index]
            latent, answers = block(encoded_peaks, peak_valid, latent, answers, probabilities)
            answers = answers.masked_fill(~candidate_valid.unsqueeze(-1), 0)
            logits = self.score(answers).squeeze(-1).masked_fill(~candidate_valid, -torch.inf)
            if prior_logits is not None:
                logits = logits + prior_logits
            logits_by_round.append(logits)
            probabilities = logits.softmax(dim=-1)
        return torch.stack(logits_by_round)


def deep_supervision_loss(logits: Tensor, positive_mask: Tensor) -> Tensor:
    """Weighted listwise cross entropy; supports multiple equivalent positives.

    The standard benchmark expects one positive per query. Multi-positive support
    here does not alter the official evaluator or its identity-matching rules.
    """
    if positive_mask.dtype != torch.bool or positive_mask.shape != logits.shape[1:]:
        raise ValueError("positive_mask must be boolean with shape [B,C]")
    if not bool(positive_mask.any(-1).all()):
        raise ValueError("Each query must have a positive candidate")
    if not bool(torch.isfinite(logits[:, positive_mask]).all()):
        raise ValueError("A labelled positive has an invalid score")
    numerator = torch.logsumexp(logits.masked_fill(~positive_mask.unsqueeze(0), -torch.inf), dim=-1)
    denominator = torch.logsumexp(logits, dim=-1)
    per_round = (denominator - numerator).mean(dim=-1)
    weights = torch.arange(1, logits.shape[0] + 1, device=logits.device, dtype=logits.dtype)
    return (per_round * (weights / weights.sum())).sum()


def pack_candidates(flat: Tensor, counts: Tensor):
    """Pack the official collator's flat candidates; counts are lengths, not offsets."""
    from torch.nn.utils.rnn import pad_sequence

    sizes = counts.detach().cpu().tolist()
    if not sizes or any(int(x) != x or x < 1 for x in sizes) or sum(sizes) != flat.shape[0]:
        raise ValueError("Candidate counts must be positive and sum to the flat length")
    sizes = [int(x) for x in sizes]
    padded = pad_sequence(flat.split(sizes), batch_first=True)
    counts_device = counts.to(flat.device)
    valid = torch.arange(padded.shape[1], device=flat.device)[None, :] < counts_device[:, None]
    return padded, valid
