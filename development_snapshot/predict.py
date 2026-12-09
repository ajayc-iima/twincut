"""Rank new supplied candidates from prepared features; no target label needed."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from torch.nn import functional as F
from experiment import make_model, resolve_device, atomic_json


def score_checkpoint(path, data, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = make_model(config).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    peaks = torch.tensor(data["peaks"][None], device=device)
    candidates = torch.tensor(data["fingerprints"][None], dtype=torch.float32, device=device)
    pm = peaks[..., 0] > 0
    cm = torch.ones(candidates.shape[:2], dtype=torch.bool, device=device)
    def features(cfg):
        value = np.concatenate((data["binned"], data["metadata"])) if cfg.get("metadata", False) else data["binned"]
        return torch.tensor(value[None], device=device)
    with torch.no_grad():
        name = config["model"]
        if name in ("binned", "deepsets", "peakfp"):
            prediction = F.normalize(model(features(config) if name == "binned" else peaks).sigmoid(), dim=-1)
            scores = (F.normalize(candidates, dim=-1) * prediction.unsqueeze(1)).sum(-1)[0]
        elif name == "dual":
            scores = model(features(config), candidates, pm, cm)[-1, 0]
        elif name == "recursive_prior":
            scores = model(peaks, candidates, pm, cm, spectrum_features=features(config["prior_config"]))[-1, 0]
        else:
            scores = model(peaks, candidates, pm, cm)[-1, 0]
    return scores.cpu()


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--fusion-config")
    parser.add_argument("--component-checkpoints", nargs=2)
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("top-k must be positive")
    torch.set_num_threads(2)
    device = resolve_device(args.device)
    data = np.load(args.features)
    if args.fusion_config:
        from ensemble_scores import probabilities
        settings = json.loads(Path(args.fusion_config).read_text())
        paths = args.component_checkpoints or [c["evaluation_summary"]["checkpoint"] for c in settings["components"]]
        probabilities_by_model, components = [], []
        for path, temperature, component in zip(paths, settings["temperatures"], settings["components"]):
            sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if sha != component["evaluation_summary"]["checkpoint_sha256"]:
                raise ValueError("Checkpoint does not match the validation-selected fusion component")
            score = score_checkpoint(path, data, device).numpy()
            probabilities_by_model.append(probabilities(score[None], temperature)[0])
            components.append(dict(checkpoint=str(Path(path).resolve()), checkpoint_sha256=sha))
        w = settings["first_weight"]
        scores = torch.from_numpy((w*probabilities_by_model[0] + (1-w)*probabilities_by_model[1]).astype(np.float32))
        provenance = dict(fusion_config=str(Path(args.fusion_config).resolve()), components=components)
    else:
        scores = score_checkpoint(args.checkpoint, data, device)
        provenance = dict(checkpoint=str(Path(args.checkpoint).resolve()),
                          checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest())
    order = scores.argsort(descending=True)[:min(args.top_k, len(scores))].tolist()
    rows = [dict(rank=rank, candidate_index=i, smiles=str(data["smiles"][i]),
                 inchikey_2d=str(data["inchikeys"][i]), score=float(scores[i]),
                 score_ties=int((scores == scores[i]).sum())) for rank,i in enumerate(order, 1)]
    report = dict(**provenance,
                  input_sha256=str(data["input_sha256"]), candidate_count=len(scores),
                  score_meaning="Model ranking score, not a calibrated probability of chemical correctness",
                  top_candidates=rows)
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
