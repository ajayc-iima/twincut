"""Synthetic correctness tests only: these do not measure chemistry performance."""

import argparse
import json
import time
from dataclasses import replace

import torch

from recursive_retriever import ModelConfig, RecursiveRetriever, deep_supervision_loss, pack_candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(7)
    device = torch.device(args.device)
    started = time.perf_counter()
    config = ModelConfig(fingerprint_dim=32, width=32, heads=4, peak_layers=1, dropout=0)
    model = RecursiveRetriever(config).to(device).eval()
    peaks = torch.rand(3, 7, 2, device=device)
    peaks[..., 0] = peaks[..., 0] * 800 + 10
    candidates = torch.randint(0, 2, (3, 5, 32), device=device).float()
    peak_valid = torch.tensor([[1, 1, 1, 1, 1, 0, 0]] * 3, dtype=torch.bool, device=device)
    candidate_valid = torch.tensor([[1, 1, 1, 1, 0]] * 3, dtype=torch.bool, device=device)
    positives = torch.zeros_like(candidate_valid)
    positives[torch.arange(3, device=device), torch.tensor([0, 1, 2], device=device)] = True
    passed = []

    logits = model(peaks, candidates, peak_valid, candidate_valid)
    assert logits.shape == (4, 3, 5)
    assert torch.isfinite(logits[:, candidate_valid]).all()
    assert torch.isneginf(logits[:, ~candidate_valid]).all()
    passed.append("finite valid scores and strict padding masks")

    permutation = torch.tensor([4, 2, 0, 6, 1, 5, 3], device=device)
    reordered = model(peaks[:, permutation], candidates, peak_valid[:, permutation], candidate_valid)
    torch.testing.assert_close(logits, reordered, atol=2e-5, rtol=2e-5)
    passed.append("peak-order invariance")

    permutation = torch.tensor([3, 4, 1, 0, 2], device=device)
    reordered = model(peaks, candidates[:, permutation], peak_valid, candidate_valid[:, permutation])
    torch.testing.assert_close(logits[..., permutation], reordered, atol=2e-5, rtol=2e-5)
    passed.append("candidate-order equivariance")

    altered_peaks, altered_candidates = peaks.clone(), candidates.clone()
    altered_peaks[~peak_valid] = 1e6
    altered_candidates[~candidate_valid] = 1e6
    altered = model(altered_peaks, altered_candidates, peak_valid, candidate_valid)
    torch.testing.assert_close(logits, altered, atol=2e-5, rtol=2e-5)
    extra_peaks = torch.cat((peaks, torch.full((3, 2, 2), 1e6, device=device)), dim=1)
    extra_candidates = torch.cat((candidates, torch.full((3, 2, 32), 1e6, device=device)), dim=1)
    extra_pm = torch.cat((peak_valid, torch.zeros(3, 2, device=device, dtype=torch.bool)), dim=1)
    extra_cm = torch.cat((candidate_valid, torch.zeros(3, 2, device=device, dtype=torch.bool)), dim=1)
    altered = model(extra_peaks, extra_candidates, extra_pm, extra_cm)
    torch.testing.assert_close(logits, altered[..., :5], atol=2e-5, rtol=2e-5)
    passed.append("padding-content and padding-length independence")

    loss = deep_supervision_loss(logits, positives)
    loss.backward()
    grad = model.blocks[0].answer_update.attn.in_proj_weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    passed.append("finite gradients through shared refinement")

    flat = torch.randn(7, 32, device=device)
    packed, valid = pack_candidates(flat, torch.tensor([2, 4, 1], device=device))
    torch.testing.assert_close(packed[valid], flat)
    passed.append("official flat-candidate pack/unpack contract")

    for ablated_config in (replace(config, rounds=1), replace(config, tied_weights=False),
                           replace(config, answer_feedback=False)):
        ablated = RecursiveRetriever(ablated_config).to(device)
        ablated_loss = deep_supervision_loss(ablated(peaks, candidates, peak_valid, candidate_valid), positives)
        ablated_loss.backward()
        assert torch.isfinite(ablated_loss)
    passed.append("single-pass, untied-depth and no-feedback controls execute")

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0)
    initial = float(loss.detach())
    for _ in range(30):
        optimizer.zero_grad(set_to_none=True)
        loss = deep_supervision_loss(model(peaks, candidates, peak_valid, candidate_valid), positives)
        loss.backward()
        optimizer.step()
    final = float(deep_supervision_loss(model(peaks, candidates, peak_valid, candidate_valid), positives).detach())
    assert final < 0.5 * initial, (initial, final)
    passed.append("memorisation of a tiny synthetic batch")

    default = RecursiveRetriever().to(device)
    default_peaks = torch.rand(2, 61, 2, device=device)
    default_peaks[..., 0] = default_peaks[..., 0] * 800 + 10
    default_candidates = torch.randint(0, 2, (2, 16, 4096), device=device).float()
    default_pm = torch.ones(2, 61, device=device, dtype=torch.bool)
    default_cm = torch.ones(2, 16, device=device, dtype=torch.bool)
    default_positive = torch.zeros_like(default_cm)
    default_positive[:, 0] = True
    default_loss = deep_supervision_loss(
        default(default_peaks, default_candidates, default_pm, default_cm), default_positive
    )
    default_loss.backward()
    assert torch.isfinite(default_loss)
    passed.append("full default configuration forward and backward")
    untied = RecursiveRetriever(replace(ModelConfig(), tied_weights=False))
    print(json.dumps({
        "status": "passed", "tests": passed, "torch_version": torch.__version__,
        "device": str(device), "synthetic_loss_before": initial, "synthetic_loss_after": final,
        "default_parameter_count": sum(p.numel() for p in default.parameters()),
        "untied_parameter_count": sum(p.numel() for p in untied.parameters()),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "benchmark_trained": False,
    }, indent=2))


if __name__ == "__main__":
    main()
