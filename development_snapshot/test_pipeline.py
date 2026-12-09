"""Data and evaluation checks using train/validation rows only."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from experiment import Cache, DualEncoder, rank_metrics
from recursive_retriever import ModelConfig, RecursiveRetriever, deep_supervision_loss


def main():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    checks = []
    assert rank_metrics([0, 1], [False, True])["hit@1"] == 1
    assert rank_metrics([1, 0], [False, True])["hit@1"] == 0
    assert rank_metrics([0, 0], [True, False])["expected_tie_hit@1"] == .5
    assert rank_metrics([0, 0, 0], [True, True, False])["hit@5"] == 1
    checks.append("top-k inclusion, short candidate lists and tie expectations")
    data = Cache()
    for query in data.query_ids[data.rows("val", 100)]:
        fp, labels, _ = data.candidates(query)
        assert labels.sum() == 1
        assert np.array_equal(fp[labels][0], data.targets[query])
    checks.append("100 real validation candidate lists contain matching target fingerprints")
    train_rows = data.rows("train")[:3]
    x, bits, pm, cm, positive = data.rank_batch(train_rows, "cpu", np.random.default_rng(17), 64, sparse=True)
    model = RecursiveRetriever(ModelConfig(width=64, peak_layers=1, dropout=0))
    encoded = model.encode_candidate_bits(*bits)
    loss = deep_supervision_loss(model(x, None, pm, cm, candidate_embeddings=encoded), positive)
    loss.backward()
    assert torch.isfinite(loss)
    checks.append("recursive forward/backward on actual training spectra and sampled negatives")
    dense = torch.randint(0, 2, (2, 4, 4096)).float()
    flat = dense.reshape(-1, 4096)
    indices = flat.nonzero()[:, 1]
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), flat.sum(-1).long().cumsum(0)))
    model.zero_grad()
    first = model.candidate_encoder(dense)
    second = model.encode_candidate_bits(indices, offsets, (2,4))
    torch.testing.assert_close(first, second, atol=2e-5, rtol=2e-5)
    first.sum().backward()
    grad = model.candidate_encoder[0].weight.grad.clone()
    model.zero_grad()
    second.sum().backward()
    torch.testing.assert_close(grad, model.candidate_encoder[0].weight.grad, atol=1e-4, rtol=1e-4)
    checks.append("sparse candidate projection equals dense projection and gradients")
    dual = DualEncoder(64, dropout=0, metadata=True)
    features = torch.tensor(data.spectrum_features(train_rows, True))
    encoded = dual.encode_candidate_bits(*bits)
    loss = deep_supervision_loss(dual(features, None, pm, cm, candidate_embeddings=encoded), positive)
    loss.backward()
    assert torch.isfinite(loss)
    checks.append("contrastive reference forward/backward with allowed formula/measurement inputs")
    report = {"status": "passed", "checks": checks, "benchmark_accuracy_claimed": False,
              "test_split_evaluated": False, "torch": torch.__version__}
    output = Path(__file__).resolve().parent / "results" / "pipeline_checks.json"
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
