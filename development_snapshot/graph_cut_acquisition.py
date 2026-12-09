"""Offline replay of one extra measured energy on matched reference-standard panels."""
import json
from collections import defaultdict

import numpy as np
from scipy.special import softmax, xlogy

from graph_cut_likelihood import (ION, Library, RESULTS, WORK, cache, interval, measurements,
                                  metadata, panel_groups, parameters)
from graph_cut_panel import hit


def predicted_ions(lib, molecules, condition, upper_mz, params):
    # A 0.02 Da histogram approximates the distribution of one future product ion.
    # Integrate the uniform noise component in the same bins as the graph predictions.
    size = max(1, int(np.ceil(upper_mz / .02)))
    rates, backgrounds = params
    spectra = []
    for m in lib.index(molecules):
        lo, hi = lib.offsets[m:m+2]
        mz = lib.mass[lo:hi] + ION[condition // 10]
        ok = (mz > 0) & (mz < upper_mz)
        bins = np.floor(mz[ok]/.02).astype(int).clip(0, size-1)
        kinds = lib.kind[lo:hi][ok]
        density = np.zeros(size)
        for rate, background in zip(rates[:, condition], backgrounds[:, condition]):
            mass = np.bincount(bins, weights=rate[kinds], minlength=size)
            if mass.sum():
                density += background/size + (1-background)*mass/mass.sum()
            else:
                density += 1./size
        spectra.append(density/len(rates))
    p = np.stack(spectra)
    np.testing.assert_allclose(p.sum(1), 1., atol=1e-6)
    return p


def information(posterior, distributions):
    marginal = posterior @ distributions
    return posterior @ xlogy(distributions, distributions/marginal).sum(1)


def main():
    lib, params = Library("panel"), parameters()
    rows, c, precursor, *_ = measurements("val")
    mol, _, panels = panel_groups("val", rows)
    meta = metadata("val")
    with np.load(WORK/"views8/val/inputs.npz") as f:
        order = f["order"]
    mist = np.load(WORK/"mist_v2_val_prob.npy", mmap_mode="r")
    fp = cache("fingerprints_packed")
    cases = []
    menus = []
    for formula, structures in sorted(panels.items()):
        if len(structures) < 2:
            continue
        panel = [mol[ix[0]] for ix in structures.values()]
        acquire = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for m, ix in zip(panel, structures.values()):
            for i in ix:
                r = meta[i]
                if r["collision_energy"]:
                    acquire[r["instrument_type"], r["adduct"]][m][float(r["collision_energy"])].append(i)
        for (instrument, adduct), runs in acquire.items():
            if set(runs) != set(panel):
                continue
            available = sorted(set.intersection(*(set(e) for e in runs.values())))
            if len(available) < 3:
                continue
            initial, lower, higher = available[0], available[len(available)//2], available[-1]
            actions = (lower, higher)
            menus.append([formula, instrument, adduct, initial, lower, higher])
            bits = np.unpackbits(fp[panel], axis=1).astype("f")
            bits /= np.linalg.norm(bits, axis=1, keepdims=True).clip(1e-8)

            def observe(indices):
                pred = mist[order[indices]]
                return pred @ bits.T / np.linalg.norm(pred, axis=1, keepdims=True).clip(1e-8)

            # Read only action metadata until the policy chooses. All candidates share
            # an identical feasible menu, independent of the hidden standard identity.
            codes = []
            for e in actions:
                observed_codes = {c[i] for m in panel for i in runs[m][e]}
                assert len(observed_codes) == 1
                codes.append(observed_codes.pop())
            for j, m in enumerate(panel):
                prepared = {}
                for i in runs[m][initial]:
                    first = observe([i])[0]
                    posterior = softmax(first/.05)
                    if precursor[i] not in prepared:
                        prepared[precursor[i]] = [predicted_ions(lib, panel, code, precursor[i]-1.5, params)
                                                   for code in codes]
                    gains = [information(posterior, d) for d in prepared[precursor[i]]]
                    action = int(np.argmax(gains))  # Lower energy on an exact tie.
                    # Expected Hit@1 from exactly one uniformly sampled recorded scan.
                    outcome = []
                    for e in actions:
                        next_scores = observe(runs[m][e])
                        outcome.append(hit(first[None]+next_scores, np.full(len(next_scores), j)).mean())
                    cases.append([m, hit(first[None], [j])[0], *outcome, np.mean(outcome),
                                  outcome[action], action, abs(gains[0]-gains[1]) > 1e-8])
    x = np.array(cases)
    names = ["first_only", "fixed_middle", "fixed_high", "uniform_random", "information_gain"]
    ids, inv = np.unique(x[:, 0], return_inverse=True)
    weights = 1/np.bincount(inv)[inv]
    result = dict(protocol="Validation reference standards grouped by known identity. All measured isomers of a formula must share instrument, adduct and at least three recorded energy settings. Start at the lowest, choose median or highest. Uniformly average outcomes of individual second scans. Score decisions equally within each molecule.",
                  start_scans=len(x), molecules=len(ids), represented_formulas=len({r[0] for r in menus}),
                  eligible_menus=len(menus), panel_molecules=len({key for g in panels.values() if len(g)>1
                                                                  for key in g}),
                  macro_top1=dict(zip(names, np.average(x[:, 1:6], weights=weights, axis=0))),
                  selected_high_fraction=float(x[:, 6].mean()), different_predicted_utility_fraction=float(x[:, 7].mean()),
                  active_minus_random_95=interval(x[:, 5]-x[:, 4], x[:, 0], macro=True),
                  active_minus_middle_95=interval(x[:, 5]-x[:, 2], x[:, 0], macro=True),
                  active_minus_high_95=interval(x[:, 5]-x[:, 3], x[:, 0], macro=True),
                  menus=menus)
    (RESULTS/"graph_cut_acquisition.json").write_text(json.dumps(result, indent=2))
    print({k:v for k, v in result.items() if k != "menus"}, flush=True)


if __name__ == "__main__":
    main()
