"""End-to-end training/evaluation on pinned MassSpecGym caches.

Training and model selection read only train/validation folds. Held-out evaluation
requires a frozen selection manifest. Every evaluation uses complete candidate
sets. Checkpoints and per-spectrum metrics are written for independent auditing.
"""
import argparse
import atexit
import csv
from collections import OrderedDict
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recursive_retriever import ModelConfig, RecursiveRetriever, deep_supervision_loss

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("MASSSPECGYM_DATA_DIR", str(ROOT.parents[1] / "work" / "massspecgym_data"))) / "cache"
RUNS = ROOT / "runs"


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf8")
    temporary.replace(path)


class Cache:
    def __init__(self):
        if not (CACHE / "cache_manifest.json").exists():
            raise RuntimeError("Complete and audited data cache is required")
        for name in ("peaks", "binned", "query_ids", "folds", "candidate_indices",
                     "candidate_offsets", "candidate_positive", "query_molecule_indices",
                     "fingerprints_packed", "inchikeys"):
            setattr(self, name, np.load(CACHE / f"{name}.npy", mmap_mode="r"))
        self._targets = None
        self.formula_features = np.load(CACHE / "formula_features.npy", mmap_mode="r") if (CACHE / "formula_features.npy").exists() else None
        self.candidate_cache = OrderedDict()
        self.hard_negative_pool = None

    @property
    def targets(self):
        # Compatibility for diagnostics; training decodes only the active batch.
        if self._targets is None:
            self._targets = np.unpackbits(self.fingerprints_packed[self.query_molecule_indices], axis=-1)
        return self._targets

    def target_batch(self, rows):
        molecules = self.query_molecule_indices[self.query_ids[rows]]
        return np.unpackbits(self.fingerprints_packed[molecules], axis=-1)

    def prepare_training_hard_negatives(self):
        """Other labelled training molecules with exactly the same formula.

        These negatives make candidate popularity less useful: both the positive
        and added negatives have measured training spectra. No held-out queries
        or labels contribute to the pool.
        """
        groups, query_formula = {}, {}
        with (CACHE / "metadata.tsv").open(encoding="utf8", newline="") as handle:
            for row, metadata in enumerate(csv.DictReader(handle, delimiter="\t")):
                if self.folds[row] != 0:
                    continue
                query = int(self.query_ids[row])
                if query in query_formula:
                    continue
                query_formula[query] = metadata["formula"]
                molecule = int(self.query_molecule_indices[query])
                groups.setdefault(metadata["formula"], {})[bytes(self.inchikeys[molecule])] = molecule
        self.hard_negative_pool = {}
        for query, formula in query_formula.items():
            key = bytes(self.inchikeys[self.query_molecule_indices[query]])
            self.hard_negative_pool[query] = np.array([molecule for other_key, molecule in groups[formula].items()
                                                       if other_key != key], dtype=np.int32)

    def spectrum_features(self, rows, metadata=False):
        features = np.asarray(self.binned[rows])
        if metadata:
            if self.formula_features is None or self.formula_features.shape[1] != 126:
                raise RuntimeError("Run prepare_metadata.py to build 126 allowed context features")
            features = np.concatenate((features, self.formula_features[rows]), axis=-1)
        return features

    def shuffled_spectrum_features(self, original_rows, source_rows, metadata=False):
        """Swap spectral channels while retaining the query's known context."""
        features = np.asarray(self.binned[source_rows])
        if metadata:
            features = np.concatenate((features, self.formula_features[original_rows]), axis=-1)
        return features

    def rows(self, fold, limit=0):
        rows = np.flatnonzero(self.folds == {"train": 0, "val": 1, "test": 2}[fold])
        if limit and limit < len(rows):
            # Fixed validation subset independent of every training seed/model.
            rows = np.sort(np.random.default_rng(20261117).choice(rows, size=limit, replace=False))
        return rows

    def candidates(self, query):
        query = int(query)
        if query in self.candidate_cache:
            value = self.candidate_cache.pop(query)
            self.candidate_cache[query] = value
            return value
        lo, hi = self.candidate_offsets[query:query+2]
        ids = np.asarray(self.candidate_indices[lo:hi])
        fingerprints = np.unpackbits(self.fingerprints_packed[ids], axis=-1)
        labels = np.asarray(self.candidate_positive[lo:hi]).copy()
        value = (fingerprints, labels, ids)
        self.candidate_cache[query] = value
        if len(self.candidate_cache) > 64:
            self.candidate_cache.popitem(last=False)
        return value

    def rank_batch(self, rows, device, rng=None, max_candidates=0, sparse=False,
                   hard_negative_count=0, hard_rng=None):
        arrays, labels = [], []
        for row in rows:
            query = int(self.query_ids[row])
            fp, target, candidate_ids = self.candidates(query)
            selection = np.arange(len(fp))
            if max_candidates and len(fp) > max_candidates:
                positive = np.flatnonzero(target)
                negatives = np.flatnonzero(~target)
                selection = np.concatenate((positive, rng.choice(negatives, size=max_candidates-len(positive), replace=False)))
            if rng is not None:
                selection = rng.permutation(selection)
            selected_fp, selected_labels = fp[selection], target[selection]
            if hard_negative_count:
                if self.folds[row] != 0 or self.hard_negative_pool is None or hard_rng is None:
                    raise ValueError("Hard-negative sampling is restricted to configured training rows")
                pool = self.hard_negative_pool[query]
                pool = pool[~np.isin(pool, candidate_ids[selection])]
                chosen = hard_rng.choice(pool, size=min(hard_negative_count, len(pool)), replace=False)
                extra_fp = np.unpackbits(self.fingerprints_packed[chosen], axis=-1)
                # Append within the original cap, then replace sampled decoys.
                room = len(chosen) if not max_candidates else max(0, max_candidates-len(selected_fp))
                append_count = min(len(chosen), room)
                replace_count = min(len(chosen)-append_count, int((~selected_labels).sum()))
                if replace_count:
                    replace = hard_rng.choice(np.flatnonzero(~selected_labels), size=replace_count, replace=False)
                    selected_fp[replace] = extra_fp[append_count:append_count+replace_count]
                if append_count:
                    selected_fp = np.concatenate((selected_fp, extra_fp[:append_count]))
                    selected_labels = np.concatenate((selected_labels, np.zeros(append_count, dtype=bool)))
                permutation = hard_rng.permutation(len(selected_fp))
                selected_fp, selected_labels = selected_fp[permutation], selected_labels[permutation]
            arrays.append(selected_fp); labels.append(selected_labels)
        count = max(map(len, arrays))
        candidates = np.zeros((len(rows), count, 4096), dtype=np.uint8 if sparse else np.float32)
        valid = np.zeros((len(rows), count), dtype=bool)
        positives = np.zeros_like(valid)
        for i, (fp, label) in enumerate(zip(arrays, labels)):
            candidates[i, :len(fp)] = fp
            valid[i, :len(fp)] = True
            positives[i, :len(fp)] = label
        peaks = torch.from_numpy(np.asarray(self.peaks[rows]).copy()).to(device)
        if sparse:
            flat = candidates.reshape(-1, 4096)
            indices = np.flatnonzero(flat.ravel()) % 4096
            offsets = np.r_[0, flat.sum(axis=1, dtype=np.int64).cumsum()]
            features = (torch.from_numpy(indices).to(device), torch.from_numpy(offsets).to(device), valid.shape)
        else:
            features = torch.from_numpy(candidates).to(device)
        return peaks, features, peaks[..., 0] > 0, torch.from_numpy(valid).to(device), torch.from_numpy(positives).to(device)


class BinnedFingerprint(nn.Module):
    """Fast train-from-scratch reference using mass and precursor-difference bins."""
    def __init__(self, width=512, dropout=0.1, metadata=False):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2128 if metadata else 2002, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, 4096),
        )

    def forward(self, x):
        return self.net(x)


class DualEncoder(nn.Module):
    """Contrastive control trained on formula-matched candidate negatives."""
    def __init__(self, width=128, dropout=0.1, metadata=False, auxiliary_fingerprint=False):
        super().__init__()
        self.width = width
        self.spectrum = nn.Sequential(nn.Linear(2128 if metadata else 2002, 2*width), nn.LayerNorm(2*width),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(2*width, width))
        self.candidate_encoder = nn.Sequential(nn.Linear(4096, width), nn.GELU(), nn.LayerNorm(width), nn.Linear(width, width))
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.fingerprint_head = nn.Linear(width, 4096) if auxiliary_fingerprint else None

    def encode_candidate_bits(self, indices, offsets, shape):
        first = self.candidate_encoder[0]
        encoded = F.embedding_bag(indices, first.weight.T, offsets, mode="sum", include_last_offset=True) + first.bias
        for layer in self.candidate_encoder[1:]:
            encoded = layer(encoded)
        return encoded.reshape(*shape, self.width)

    def forward(self, features, candidates, pm, cm, *, candidate_embeddings=None, return_aux=False):
        encoded = self.spectrum(features)
        spectrum = F.normalize(encoded, dim=-1)
        if candidate_embeddings is None:
            candidate_embeddings = self.candidate_encoder(candidates)
        candidates = F.normalize(candidate_embeddings, dim=-1)
        scores = (candidates * spectrum.unsqueeze(1)).sum(-1) * self.log_scale.clamp(max=math.log(100)).exp()
        logits = scores.masked_fill(~cm, -torch.inf).unsqueeze(0)
        if return_aux:
            if self.fingerprint_head is None:
                raise ValueError("Auxiliary fingerprint head is not configured")
            return logits, self.fingerprint_head(encoded)
        return logits


class PriorRecursive(nn.Module):
    """Learn recursive corrections to a frozen retrieval reference.

    The zero-initialised correction head starts at the reference ranking. Both
    one-pass and recursive controls use the same frozen prior and same features.
    """
    def __init__(self, config):
        super().__init__()
        self.prior_config = config["prior_config"]
        self.prior = make_model(self.prior_config)
        self.prior.requires_grad_(False)
        self.refiner = RecursiveRetriever(ModelConfig(width=config["width"], peak_layers=config["peak_layers"],
            rounds=config["rounds"], dropout=config["dropout"], tied_weights=not config["untied"],
            answer_feedback=not config["no_feedback"], mass_frequencies=config.get("mass_frequencies", 16),
            mass_frequency_max=config.get("mass_frequency_max", 1000.0)))
        nn.init.zeros_(self.refiner.score[-1].weight)
        nn.init.zeros_(self.refiner.score[-1].bias)
        initial_scale = 20.0 if self.prior_config["model"] == "binned" else 1.0
        initial_scale /= config.get("prior_temperature", 1.0)
        self.log_prior_scale = nn.Parameter(torch.tensor(math.log(initial_scale)))

    def train(self, mode=True):
        super().train(mode)
        self.prior.eval()
        return self

    def encode_candidate_bits(self, *args):
        return self.refiner.encode_candidate_bits(*args)

    def forward(self, peaks, candidates, pm, cm, *, candidate_embeddings=None, spectrum_features=None, fingerprint_bits=None):
        with torch.no_grad():
            if self.prior_config["model"] == "dual":
                prior_embeddings = self.prior.encode_candidate_bits(*fingerprint_bits) if candidates is None else None
                prior_scores = self.prior(spectrum_features, candidates, pm, cm, candidate_embeddings=prior_embeddings)[0]
            else:
                prediction = F.normalize(self.prior(spectrum_features).sigmoid(), dim=-1)
                if candidates is not None:
                    normalised = F.normalize(candidates, dim=-1)
                    prior_scores = torch.bmm(normalised, prediction.unsqueeze(-1)).squeeze(-1)
                else:
                    indices, offsets, shape = fingerprint_bits
                    counts = offsets[1:] - offsets[:-1]
                    candidate_ids = torch.arange(counts.numel(), device=prediction.device).repeat_interleave(counts)
                    sample_ids = torch.div(candidate_ids, shape[1], rounding_mode="floor")
                    values = prediction[sample_ids, indices]
                    total = prediction.new_zeros(counts.numel()).scatter_add_(0, candidate_ids, values)
                    prior_scores = (total / counts.clamp_min(1).sqrt()).reshape(*shape)
        # Never multiply a learnable scale by masked -inf: its backward pass
        # would accumulate 0 * -inf and corrupt the scale with NaN gradients.
        prior_scores = prior_scores.masked_fill(~cm, 0)
        prior_logits = prior_scores * self.log_prior_scale.clamp(max=math.log(100)).exp()
        prior_logits = prior_logits.masked_fill(~cm, -torch.inf)
        return self.refiner(peaks, candidates, pm, cm, candidate_embeddings=candidate_embeddings, prior_logits=prior_logits)


class PeakFingerprint(nn.Module):
    """Transformer or DeepSets control with identical compact peak input features.

    This compact DeepSets control is NOT the official 11,994-Fourier-feature
    model; published reference scores must not be described as reproduced here.
    """
    def __init__(self, width=128, dropout=0.1, deepsets=False):
        super().__init__()
        self.register_buffer("freqs", torch.logspace(0, 4, 64))
        self.project = nn.Linear(131, width)
        self.deepsets = deepsets
        if deepsets:
            self.encoder = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        else:
            layer = nn.TransformerEncoderLayer(width, 4, 4*width, dropout, "gelu", batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width), nn.GELU(), nn.Dropout(dropout), nn.Linear(2*width, 4096))

    def forward(self, peaks):
        valid = peaks[..., 0] > 0
        mz = peaks[..., :1] / 1000
        intensity = peaks[..., 1:2].clamp_min(0)
        phase = 2 * math.pi * mz * self.freqs
        x = self.project(torch.cat((mz, intensity, intensity.sqrt(), phase.sin(), phase.cos()), dim=-1))
        x = self.encoder(x) if self.deepsets else self.encoder(x, src_key_padding_mask=~valid)
        x = (x * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return self.readout(x)


def make_model(config):
    name = config["model"]
    if name == "recursive_prior":
        return PriorRecursive(config)
    if name == "binned":
        return BinnedFingerprint(config["width"], config["dropout"], config.get("metadata", False))
    if name == "dual":
        return DualEncoder(config["width"], config["dropout"], config.get("metadata", False),
                           auxiliary_fingerprint=config.get("aux_fp_weight", 0) > 0)
    if name in ("peakfp", "deepsets"):
        return PeakFingerprint(config["width"], config["dropout"], deepsets=name == "deepsets")
    return RecursiveRetriever(ModelConfig(width=config["width"], peak_layers=config["peak_layers"],
        rounds=config["rounds"], dropout=config["dropout"], tied_weights=not config["untied"],
        answer_feedback=not config["no_feedback"], mass_frequencies=config.get("mass_frequencies", 16),
        mass_frequency_max=config.get("mass_frequency_max", 1000.0)))


def fingerprint_loss(logits, targets, bce_weight):
    prediction = logits.sigmoid()
    cosine = 1 - F.cosine_similarity(prediction, targets, dim=-1).mean()
    return cosine + bce_weight * F.binary_cross_entropy_with_logits(logits, targets)


def rank_metrics(scores, labels):
    """Official top-k inclusion plus an explicit expected-tie diagnostic."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all() or not labels.any():
        raise ValueError("Invalid score vector or missing correct candidate")
    best = scores[labels].max()
    greater = int((scores > best).sum())
    equal = scores == best
    tied = int(equal.sum())
    positives = int((equal & labels).sum())
    values = {}
    for k in (1, 5, 20):
        available = min(tied, max(0, min(k, len(scores)) - greater))
        if available == 0:
            hit = 0.0
        elif available > tied - positives:
            hit = 1.0
        else:
            miss = 1.0
            for j in range(available):
                miss *= (tied - positives - j) / (tied - j)
            hit = 1 - miss
        values[f"expected_tie_hit@{k}"] = hit
        # TorchMetrics retrieval_hit_rate uses argsort, not torch.topk. Their
        # tie ordering can differ, so match the actual official operation.
        top = torch.argsort(torch.tensor(scores, dtype=torch.float32), descending=True)[:min(k, len(scores))].numpy()
        values[f"hit@{k}"] = float(labels[top].any())
    values["rank_lower"] = greater + 1
    values["top_score_ties"] = int((scores == scores.max()).sum())
    return values


@torch.no_grad()
def evaluate(model, data, config, fold="val", limit=0, save_path=None, shuffle_spectra=False):
    model.eval()
    device = next(model.parameters()).device
    rows = data.rows(fold, limit)
    started = time.monotonic()
    records = []
    score_storage = np.full((len(rows), 256), -np.inf, dtype=np.float32) if save_path else None
    label_storage = np.zeros((len(rows), 256), dtype=bool) if save_path else None
    count_storage = np.zeros(len(rows), dtype=np.int32) if save_path else None
    fingerprint_model = config["model"] not in ("recursive", "recursive_prior", "dual")
    predictions = None
    input_rows = rows.copy()
    if shuffle_spectra:
        rng_shuffle = np.random.default_rng(777)
        groups = (np.floor(data.formula_features[rows, 119]*1000/25).astype(int)
                  + data.formula_features[rows, 121].astype(int)*100)
        for group in np.unique(groups):
            positions = np.flatnonzero(groups == group)
            input_rows[positions] = rng_shuffle.permutation(input_rows[positions])
    if fingerprint_model:
        predictions = np.empty((len(rows), 4096), dtype=np.float32)
        for lo in range(0, len(rows), 256):
            ri = input_rows[lo:lo+256]
            if config["model"] == "binned":
                source = data.shuffled_spectrum_features(rows[lo:lo+len(ri)], ri, config.get("metadata", False))
            else:
                source = np.asarray(data.peaks[ri]).copy()
                source[:, 0] = data.peaks[rows[lo:lo+len(ri)], 0]
            inputs = torch.tensor(np.asarray(source), dtype=torch.float32, device=device)
            predictions[lo:lo+len(ri)] = F.normalize(model(inputs).sigmoid(), dim=-1).cpu().numpy()
        # Group identical candidate sets to avoid decoding and copying them repeatedly.
        row_positions = np.argsort(data.query_ids[rows], kind="stable")
        group_queries = data.query_ids[rows[row_positions]]
        boundaries = np.r_[0, np.flatnonzero(np.diff(group_queries)) + 1, len(rows)]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            positions = row_positions[start:end]
            query = int(group_queries[start])
            fp, labels, ids = data.candidates(query)
            fp_tensor = F.normalize(torch.tensor(fp, dtype=torch.float32, device=device), dim=-1)
            scores = torch.tensor(predictions[positions], device=device) @ fp_tensor.T
            for pos, score in zip(positions, scores.cpu().numpy()):
                if save_path:
                    score_storage[pos, :len(labels)] = score
                    label_storage[pos, :len(labels)] = labels
                    count_storage[pos] = len(labels)
                metric = rank_metrics(score, labels)
                records.append({"row": int(rows[pos]), "query": query, "candidates": len(labels),
                    "prediction_molecule": int(ids[int(torch.as_tensor(score, dtype=torch.float32).argsort(descending=True)[0])]), **metric})
    else:
        for lo in range(0, len(rows), config.get("eval_batch", 4)):
            ri = rows[lo:lo+config.get("eval_batch", 4)]
            sparse = device.type != "privateuseone"
            peaks, candidates, pm, cm, labels = data.rank_batch(ri, device, sparse=sparse)
            if shuffle_spectra:
                peaks = torch.tensor(np.asarray(data.peaks[input_rows[lo:lo+len(ri)]]), device=device)
                peaks[:, 0] = torch.tensor(np.asarray(data.peaks[ri, 0]), device=device)
                pm = peaks[..., 0] > 0
            if config["model"] == "dual":
                source_rows = input_rows[lo:lo+len(ri)] if shuffle_spectra else ri
                peaks = torch.tensor(data.shuffled_spectrum_features(ri, source_rows, config.get("metadata", False)), device=device)
            embeddings = model.encode_candidate_bits(*candidates) if sparse else None
            extra = {}
            if config["model"] == "recursive_prior":
                source_rows = input_rows[lo:lo+len(ri)] if shuffle_spectra else ri
                prior_features = data.shuffled_spectrum_features(ri, source_rows, config["prior_config"].get("metadata", False))
                extra = {"spectrum_features": torch.tensor(prior_features, device=device), "fingerprint_bits": candidates if sparse else None}
            logits = model(peaks, None if sparse else candidates, pm, cm, candidate_embeddings=embeddings, **extra)[-1].cpu().numpy()
            for offset, (row, score, label, valid) in enumerate(zip(ri, logits, labels.cpu().numpy(), cm.cpu().numpy())):
                query = int(data.query_ids[row])
                _, _, ids = data.candidates(query)
                if save_path:
                    score_storage[lo+offset, :len(ids)] = score[valid]
                    label_storage[lo+offset, :len(ids)] = label[valid]
                    count_storage[lo+offset] = len(ids)
                metric = rank_metrics(score[valid], label[valid])
                records.append({"row": int(row), "query": query, "candidates": len(ids),
                    "prediction_molecule": int(ids[int(torch.as_tensor(score[valid], dtype=torch.float32).argsort(descending=True)[0])]), **metric})
    records.sort(key=lambda r: r["row"])
    result = {"fold": fold, "spectra": len(records), "limit": limit, "shuffle_spectra": shuffle_spectra,
        "seconds": time.monotonic()-started, "hit@1": float(np.mean([r["hit@1"] for r in records])),
        "hit@5": float(np.mean([r["hit@5"] for r in records])), "hit@20": float(np.mean([r["hit@20"] for r in records])),
        "expected_tie_hit@1": float(np.mean([r["expected_tie_hit@1"] for r in records])),
        "tied_top_predictions": sum(r["top_score_ties"] > 1 for r in records),
        "metric_implementation": "torchmetrics retrieval_hit_rate: float32 torch.argsort(descending=True)"}
    if save_path:
        score_path = Path(save_path).with_suffix(".scores.npz")
        score_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(score_path, scores=score_storage, labels=label_storage, counts=count_storage,
                            rows=rows, query_ids=data.query_ids[rows], fold=np.array(fold))
        result["score_file"] = str(score_path)
        atomic_json(save_path, {"summary": result, "per_spectrum": records})
    return result


def train(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    config = vars(args).copy()
    prior_checkpoint = None
    if args.model == "recursive_prior":
        if not args.prior_checkpoint:
            raise ValueError("recursive_prior requires a frozen --prior-checkpoint")
        prior_path = Path(args.prior_checkpoint)
        prior_checkpoint = torch.load(prior_path, map_location="cpu", weights_only=False)
        if prior_checkpoint["config"]["model"] not in ("binned", "dual"):
            raise ValueError("Residual experiment requires a fingerprint or contrastive prior")
        config["prior_config"] = prior_checkpoint["config"]
        with prior_path.open("rb") as handle:
            config["prior_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    run = RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)
    if (run / "config.json").exists() and not args.resume:
        raise RuntimeError("Run exists; use a new name or --resume")
    if args.resume:
        old_config = json.loads((run / "config.json").read_text())
        permitted_changes = {"resume", "epochs", "hours", "max_steps", "threads", "device"}
        defaults = {"metadata": False, "prior_temperature": 1.0, "mass_frequencies": 16, "mass_frequency_max": 1000.0,
                    "aux_fp_weight": 0.0, "hard_negatives": 0}
        changed = [key for key in config if key not in permitted_changes and config[key] != old_config.get(key, defaults.get(key))]
        if changed:
            raise ValueError(f"Resume cannot change experimental settings: {changed}")
    atomic_json(run / "config.json", config)
    if not (run / "source.zip").exists():
        with zipfile.ZipFile(run / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for source in ROOT.glob("*.py"):
                archive.write(source, source.name)
    data = Cache()
    if args.hard_negatives:
        data.prepare_training_hard_negatives()
    device = resolve_device(args.device)
    model = make_model(config).to(device)
    if prior_checkpoint is not None:
        model.prior.load_state_dict(prior_checkpoint["model"])
        if config["prior_config"]["model"] == "dual" and config["width"] == config["prior_config"]["width"]:
            model.refiner.candidate_encoder.load_state_dict(model.prior.candidate_encoder.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False)
    rng = np.random.default_rng(args.seed)
    hard_rng = np.random.default_rng(args.seed + 1000000)
    best = -1.0
    start_epoch, step, elapsed_before = 0, 0, 0.0
    if args.resume:
        previous = torch.load(run / "latest.pt", map_location=device, weights_only=False)
        model.load_state_dict(previous["model"]); optimizer.load_state_dict(previous["optimizer"])
        start_epoch, step, best = previous["epoch"], previous["step"], previous["best"]
        elapsed_before = previous["elapsed_seconds"]
        rng.bit_generator.state = previous["numpy_rng"]
        if "hard_negative_rng" in previous:
            hard_rng.bit_generator.state = previous["hard_negative_rng"]
        torch.set_rng_state(previous["torch_rng"].cpu())
    train_rows = data.rows("train")
    assert np.all(data.folds[train_rows] == 0)
    if args.train_limit:
        train_rows = np.random.default_rng(20261117).choice(train_rows, min(args.train_limit, len(train_rows)), replace=False)
    print(json.dumps({"run": args.name, "parameters": sum(p.numel() for p in model.parameters()),
                      "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                      "train_rows": len(train_rows), "device": str(device), "threads": torch.get_num_threads()}), flush=True)
    started, last_log = time.monotonic(), time.monotonic()
    stop = False
    for epoch in range(start_epoch, args.epochs):
        model.train()
        order = rng.permutation(train_rows)
        losses, examples, batches = 0.0, 0, 0
        epoch_started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        for lo in range(0, len(order), args.batch_size):
            rows = order[lo:lo+args.batch_size]
            if config["model"] in ("recursive", "recursive_prior", "dual"):
                sparse = device.type != "privateuseone"
                peaks, candidates, pm, cm, labels = data.rank_batch(rows, device, rng, args.train_candidates, sparse=sparse,
                    hard_negative_count=args.hard_negatives, hard_rng=hard_rng)
                if config["model"] == "dual":
                    peaks = torch.tensor(data.spectrum_features(rows, config.get("metadata", False)), device=device)
                embeddings = model.encode_candidate_bits(*candidates) if sparse else None
                extra = {}
                if config["model"] == "recursive_prior":
                    prior_features = data.spectrum_features(rows, config["prior_config"].get("metadata", False))
                    extra = {"spectrum_features": torch.tensor(prior_features, device=device), "fingerprint_bits": candidates if sparse else None}
                if config["model"] == "dual" and args.aux_fp_weight > 0:
                    logits, fingerprint_logits = model(peaks, None if sparse else candidates, pm, cm,
                        candidate_embeddings=embeddings, return_aux=True)
                    targets = torch.tensor(data.target_batch(rows), dtype=torch.float32, device=device)
                    loss = deep_supervision_loss(logits, labels) + args.aux_fp_weight * fingerprint_loss(fingerprint_logits, targets, args.bce_weight)
                else:
                    loss = deep_supervision_loss(model(peaks, None if sparse else candidates, pm, cm, candidate_embeddings=embeddings, **extra), labels)
            else:
                source = data.spectrum_features(rows, config.get("metadata", False)) if config["model"] == "binned" else data.peaks[rows]
                inputs = torch.tensor(np.asarray(source), dtype=torch.float32, device=device)
                targets = torch.tensor(data.target_batch(rows), dtype=torch.float32, device=device)
                loss = fingerprint_loss(model(inputs), targets, args.bce_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            (loss / args.accumulate).backward()
            batches += 1
            if batches % args.accumulate == 0 or lo + args.batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
                step += 1
            losses += float(loss.detach()) * len(rows); examples += len(rows)
            if time.monotonic() - last_log >= 30:
                print(json.dumps({"epoch": epoch+1, "step": step, "examples": examples,
                    "loss": losses/examples, "elapsed_seconds": round(elapsed_before+time.monotonic()-started)}), flush=True)
                last_log = time.monotonic()
            if args.max_steps and step >= args.max_steps or args.hours and elapsed_before+time.monotonic()-started >= args.hours*3600:
                stop = True
                break
        result = evaluate(model, data, config, limit=args.val_limit, save_path=run / "validation_latest.json")
        elapsed = elapsed_before + time.monotonic() - started
        improved = result["hit@1"] > best
        best = max(best, result["hit@1"])
        record = {"epoch": epoch+1, "step": step, "train_loss": losses/max(1,examples), "examples": examples,
                  "epoch_seconds": time.monotonic()-epoch_started, "elapsed_seconds": elapsed,
                  "validation": result, "best_hit@1": best}
        with (run / "history.jsonl").open("a", encoding="utf8") as out:
            out.write(json.dumps(record)+"\n")
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": config,
            "epoch": epoch+1, "step": step, "best": best, "elapsed_seconds": elapsed,
            "numpy_rng": rng.bit_generator.state, "hard_negative_rng": hard_rng.bit_generator.state,
            "torch_rng": torch.get_rng_state()}
        temporary = run / "latest.tmp"
        checkpoint = cpu_tree(checkpoint)
        torch.save(checkpoint, temporary); temporary.replace(run / "latest.pt")
        if improved:
            torch.save({k:v for k,v in checkpoint.items() if k != "optimizer"}, run / "best.pt")
        atomic_json(run / "status.json", record)
        print(json.dumps(record), flush=True)
        if stop:
            break
    atomic_json(run / "finished.json", {"best_validation_hit@1": best, "elapsed_seconds": elapsed_before+time.monotonic()-started,
                                       "test_evaluated": False, "checkpoint": str(run / "best.pt")})


def evaluate_checkpoint(args):
    path = Path(args.checkpoint).resolve()
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if args.fold == "test":
        if not args.selection:
            raise RuntimeError("Test evaluation requires --selection frozen.json")
        selection = json.loads(Path(args.selection).read_text())
        if digest not in selection.get("checkpoint_sha256", []):
            raise RuntimeError("Checkpoint is not listed in frozen selection manifest")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    config["eval_batch"] = args.batch_size
    model = make_model(config).to(resolve_device(args.device))
    model.load_state_dict(checkpoint["model"])
    result = evaluate(model, Cache(), config, fold=args.fold, limit=args.limit,
                      save_path=args.output, shuffle_spectra=args.shuffle_spectra)
    result.update(checkpoint=str(path), checkpoint_sha256=digest,
                  checkpoint_epoch=checkpoint["epoch"], checkpoint_step=checkpoint["step"])
    report = json.loads(Path(args.output).read_text())
    report["summary"] = result
    atomic_json(args.output, report)
    print(json.dumps(result, indent=2), flush=True)


def resolve_device(name):
    if name == "dml":
        import torch_directml
        # Avoid a fused evaluation-only attention path that may fall back to CPU.
        torch.backends.mha.set_fastpath_enabled(False)
        return torch_directml.device()
    return torch.device(name)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--name", required=True)
    tr.add_argument("--model", choices=["binned", "peakfp", "deepsets", "recursive", "recursive_prior", "dual"], default="binned")
    tr.add_argument("--metadata", action="store_true")
    tr.add_argument("--prior-checkpoint")
    tr.add_argument("--prior-temperature", type=float, default=1.0)
    tr.add_argument("--mass-frequencies", type=int, default=16)
    tr.add_argument("--mass-frequency-max", type=float, default=1000.0)
    tr.add_argument("--width", type=int, default=256)
    tr.add_argument("--dropout", type=float, default=0.1)
    tr.add_argument("--rounds", type=int, default=4)
    tr.add_argument("--peak-layers", type=int, default=2)
    tr.add_argument("--untied", action="store_true")
    tr.add_argument("--no-feedback", action="store_true")
    tr.add_argument("--seed", type=int, default=17)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--weight-decay", type=float, default=0.01)
    tr.add_argument("--bce-weight", type=float, default=0.2)
    tr.add_argument("--aux-fp-weight", type=float, default=0.0)
    tr.add_argument("--hard-negatives", type=int, default=0)
    tr.add_argument("--batch-size", type=int, default=128)
    tr.add_argument("--accumulate", type=int, default=1)
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--hours", type=float, default=0)
    tr.add_argument("--max-steps", type=int, default=0)
    tr.add_argument("--train-limit", type=int, default=0)
    tr.add_argument("--val-limit", type=int, default=1024)
    tr.add_argument("--train-candidates", type=int, default=64)
    tr.add_argument("--eval-batch", type=int, default=4)
    tr.add_argument("--resume", action="store_true")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--fold", choices=["val", "test"], default="val")
    ev.add_argument("--selection")
    ev.add_argument("--limit", type=int, default=0)
    ev.add_argument("--output", required=True)
    ev.add_argument("--batch-size", type=int, default=4)
    ev.add_argument("--shuffle-spectra", action="store_true")
    for p in (tr, ev):
        p.add_argument("--device", default="cpu")
        p.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    # Prevent sleep only for the lifetime of this explicitly requested run.
    # This does not change the user's persistent Windows power configuration.
    import sys
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        atexit.register(lambda: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000))
    if args.command == "train":
        train(args)
    else:
        evaluate_checkpoint(args)


if __name__ == "__main__":
    main()
