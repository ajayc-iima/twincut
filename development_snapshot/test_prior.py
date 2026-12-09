"""Check frozen contrastive priors, masks and CPU/DirectML gradients."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from experiment import Cache, PriorRecursive, resolve_device
from recursive_retriever import deep_supervision_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(17)
    root = Path(__file__).resolve().parent
    cp = torch.load(root / "references" / "dual_epoch3.pt", map_location="cpu", weights_only=False)
    cfg = dict(width=128, peak_layers=2, rounds=4, dropout=0, untied=False,
               no_feedback=False, prior_temperature=8., prior_config=cp["config"],
               mass_frequencies=64, mass_frequency_max=100000.)
    model = PriorRecursive(cfg)
    model.prior.load_state_dict(cp["model"])
    model.refiner.candidate_encoder.load_state_dict(model.prior.candidate_encoder.state_dict())
    data = Cache()
    training = data.rows("train")
    counts = np.diff(data.candidate_offsets)[data.query_ids[training]]
    rows = np.array([training[0], training[np.flatnonzero((counts > 1) & (counts < 32))[0]], training[-1]])
    device = resolve_device(args.device)
    model = model.to(device).train()
    x, candidates, pm, cm, labels = data.rank_batch(rows, device, np.random.default_rng(17), 64, sparse=False)
    # Force at least one padding location to test masked-scale derivatives.
    assert (~cm).any()
    features = torch.tensor(data.spectrum_features(rows, True), device=device)
    output = model(x, candidates, pm, cm, spectrum_features=features)
    prior = model.prior(features, candidates, pm, cm)[0] / 8
    torch.testing.assert_close(output[-1][cm], prior[cm], atol=1e-5, rtol=1e-5)
    assert not model.prior.training
    loss = deep_supervision_loss(output, labels)
    loss.backward()
    assert all(p.grad is None for p in model.prior.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.refiner.parameters())
    assert torch.isfinite(model.log_prior_scale.grad)
    checks = ["zero correction preserves calibrated prior", "frozen prior remains in eval mode without gradients",
              "all trainable gradients finite with padded candidates", "higher-resolution peak features forward/backward"]
    if args.device == "cpu":
        model.eval()
        sparse = data.rank_batch(rows, device, np.random.default_rng(17), 64, sparse=True)
        sx, bits, spm, scm, _ = sparse
        encoded = model.encode_candidate_bits(*bits)
        sparse_out = model(sx, None, spm, scm, candidate_embeddings=encoded,
                           spectrum_features=features, fingerprint_bits=bits)
        torch.testing.assert_close(output.detach()[..., cm], sparse_out[..., cm], atol=1e-5, rtol=1e-5)
        checks.append("dense and sparse calibrated-prior predictions agree")
    report = dict(device=args.device, torch=torch.__version__, loss=float(loss.detach()),
                  checks=checks, status="passed", test_used=False)
    (root / "results" / f"dual_prior_checks_{args.device}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
