"""Training the forward model on MassSpecGym training spectra.

Each step draws 64 panels; for each panel one of the target's spectra is drawn and scored against the target and up
to five rivals. The loss is listwise cross-entropy at temperature tau = 0.35 minus lam = 0.35 times the target's
mean log-likelihood. AdamW (lr 1e-3, weight decay 1e-4), 200 warm-up steps then cosine decay, 12 epochs, gradient
clipping at 5. The single-bond model starts from the rate table with zero corrections; the two-bond model starts from
the trained single-bond model (seed 1051) with its two-bond kinds 2 nats below the median single-bond rate.
"""
import math
import time

import numpy as np

from .model import build, pair_scores, Batcher

BATCH = 64
NEGATIVES = 5
EPOCHS = 12
TAU = .35
LAMBDA = .35
LR = 1e-3


def train(bundle, lib, pairs, rate_table, seed, out, two_bond=False, init=None, device="cpu", max_steps=0, log=print):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device(device)
    batcher = Batcher(bundle, lib, pairs if two_bond else None, device)
    init_seed = 1051 if two_bond else seed
    torch.manual_seed(seed)
    model = build(rate_table[f"logbase_{init_seed}"], rate_table[f"bglogit_{init_seed}"], two_bond).to(dev)
    if init is not None:
        missing, unexpected = model.load_state_dict(torch.load(init, map_location=dev, weights_only=True), strict=False)
        assert not unexpected and all(k.split(".")[0] in ("kind2", "hyp2", "v", "v2", "logbase2") for k in missing)
    ps, pso = bundle["panel_spec"], bundle["panel_spec_off"]
    pc, pco = bundle["panel_cand"], bundle["panel_cand_off"]
    npanel = len(pso) - 1
    steps_per_epoch = math.ceil(npanel / BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    total = EPOCHS * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1., (s + 1) / 200) * .5 * (1 + math.cos(math.pi * s / total)))
    t0 = time.monotonic()
    for epoch in range(EPOCHS):
        rng = np.random.default_rng([seed, epoch])
        sequence = rng.permutation(npanel)
        pick = rng.random((npanel, 1))
        running, n = 0., 0
        for step, bidx in enumerate(np.array_split(sequence, steps_per_epoch)):
            spec_sel, cand = [], []
            for b in bidx:
                s = ps[pso[b]:pso[b + 1]]
                c = pc[pco[b]:pco[b + 1]]
                spec_sel.append(s[int(pick[b, 0] * len(s))])
                neg = c[1:]
                if len(neg) > NEGATIVES:
                    neg = neg[np.random.default_rng([seed, epoch, int(b)]).permutation(len(neg))[:NEGATIVES]]
                cand.append(np.r_[c[0], neg])
            pid = batcher.pairs(np.concatenate([np.full(len(x), s) for s, x in zip(spec_sel, cand)]),
                                np.concatenate(cand))
            g, w = batcher.tensors(pid)
            raw = pair_scores(model, g, w, batcher.weight, batcher.c)
            lens = [len(x) for x in cand]
            logits = torch.full((len(cand), NEGATIVES + 1), -torch.inf, device=dev)
            rr = torch.split(raw, lens)
            for i, r in enumerate(rr):
                logits[i, :len(r)] = r / TAU
            target = torch.stack([r[0] for r in rr])
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(cand), dtype=torch.long, device=dev)) \
                - LAMBDA * target.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            sched.step()
            running += loss.item() * len(cand)
            n += len(cand)
            if max_steps and step + 1 >= max_steps:
                log(f"seed {seed}: stopped after {max_steps} steps, loss {running / n:.5f}")
                return model
        log(f"seed {seed} epoch {epoch + 1} loss {running / n:.5f} ({time.monotonic() - t0:.0f} s)")
    torch.save(model.state_dict(), out)
    return model
