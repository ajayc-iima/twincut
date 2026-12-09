# Plan: close out graph-cut work, then gated / stacked graph evidence

Planned by Claude Opus (frontier) on 2026-11-25; executed by Claude Haiku. Reviewed by Sonnet.

## Findings (verified read-only)
1. Both graph-cut models fail their development gate: `results/graph_cut_validation.json` adopt=False (+2.17 pts < 3-pt gate); `results/graph_cut_ring_validation.json` adopt=False. `graph_cut_likelihood.py paper` raises by design; `results/graph_cut_exact.json` will never exist. The only Table 3 run left is `graph_cut_ring_attention.py paper` (incumbent + 1.0×single + 0.25×ring = the "week-six challenger", reported regardless of gate).
2. The interrupted run finished single-bond paper scoring (`work/graph_cut10/paper*.npy`) and died inside ring scoring; `work/graph_cut_ring10/paper.npy` is missing (rebuilt by the stage).
3. Uncommitted diff in `paper()` is correct.
4. `set9.py` trained (`references/set9.ubj`) but never scored, against the stale Round-8 base. `reverse9.py`, `evidence9.py` never ran. Park all three (leave untracked; do not delete).
5. Ceilings: val top-5 84.17% vs top-1 63.97%; target in paper top-16 for 15,436 but only 11,174 ranked first. The 6,709 no-target-path val spectra lose 3.75 pts (~252 hits, ≤ +1.3 pts if perfectly gated).
6. Plain `python` has xgboost 3.4.1; no LightGBM. finalist9 val delta is out-of-fold; paper delta from a model fit on all validation.

Helper locations: `load, normalized, tied, official, digest, ROOT, WORK, RESULTS, CACHE` come from `round8_evaluate` and are re-exported by `graph_cut_likelihood`; `Library, measurements, lower, incumbent, interval, GRID, SEEDS, ION, OUT` are defined in `graph_cut_likelihood`; `support()` is in `graph_cut_evidence_audit.py`.

## Global rules for the executor
- Working dir `C:/Users/chou_/Documents/Codex/2026-11-16/let/outputs/plaksha_spectral_project`; plain `python` unless told otherwise.
- FORBIDDEN: choosing any weight/cell/threshold/feature/hyperparameter from paper/Table 3 numbers; running any `paper` stage more than once per experiment; editing or regenerating existing `results/*.json` (except new files named here); any `git push`, `reset --hard`, `checkout -- <file>`, rebase, amend; deleting/moving anything under `../../work` or `references/`; typing a number into a doc that a command here did not print; installing packages; touching `set9.py`, `reverse9.py`, `evidence9.py`, `references/set9.ubj`.
- On any traceback, failed assert, KeyError, or STOP condition: stop, report the last 40 lines of output, do not improvise a fix.

## Phase A — close out current work

**A0 Preflight.** `git branch --show-current; git status --short | grep -v '^A '; ls ../../work/graph_cut_ring10/paper ../../work/graph_cut10/paper.npy`. Expect non-`A` lines exactly: `AM graph_cut_ring_attention.py`, `?? evidence9.py`, `?? references/set9.ubj`, `?? results/graph_cut_ring_paper_run.log`, `?? results/graph_cut_ring_validation.json`, `?? reverse9.py`, `?? set9.py` (plus `?? PLAN_NEXT.md`). STOP if anything else differs or `results/graph_cut_ring_exact.json` exists.

**Revision (Sonnet, 11:56):** the "interrupted" run was in fact still running from an earlier process and completed at 11:53:29, writing `results/graph_cut_ring_exact.json` and the full log. That is the single permitted paper run. A0's "exact.json exists" STOP is therefore expected; SKIP A1 entirely and continue from A2.

**A1 (SKIPPED — already ran once) Run the challenger once** (background, ≤60 min): `python graph_cut_ring_attention.py paper 2>&1 | tee results/graph_cut_ring_paper_run.log`. Expected 8–15 min. Code asserts checkpoint hashes and `old.sum(0)==[11288,14656,15721]`. STOP on >45 min, Traceback, AssertionError, or kill. Do not rerun.

**A2 Sanity check** (do not edit JSON):
```
python -c "import json;r=json.load(open('results/graph_cut_ring_exact.json'));assert r['spectra']==17556;assert round(r['baseline'][0]*17556)==11288;a=r['input_audit'];assert a['same_query_ids']==17556;print(r['counts'],[round(100*x,2) for x in r['metrics']],[round(100*x,2) for x in r['gain95']],r['rescued'],r['lost'],[round(100*x,2) for x in r['molecule_macro']],a['same_selected_masses_within_0001_Da'],r['development_adoption_gate'],r['ring_weight'])"
```
Expect gate False, ring_weight 0.25. `counts[0] < 11288` is a valid negative result — record it, don't stop.

**A3 Docs** (printed numbers only). Print the paragraph:
```
python -c "import json;r=json.load(open('results/graph_cut_ring_exact.json'));c=r['counts'];g=r['gain95'];m=r['molecule_macro'];mg=r['molecule_macro_gain95'];print(f\"On the published Table 3 lists the validation-selected challenger (incumbent + single-bond density + 0.25 x two-bond attention) ranked the correct molecule first for {c[0]:,} of 17,556 spectra ({100*c[0]/17556:.2f}%), against 11,288 (64.30%) for the frozen baseline. Top-5 and top-20 counts were {c[1]:,} and {c[2]:,}. The paired top-1 change had a molecule-cluster bootstrap 95% interval of {100*g[0]:+.2f} to {100*g[1]:+.2f} points ({r['rescued']} rescued, {r['lost']} lost). Molecule-macro top-1 moved from {100*m[0]:.2f}% to {100*m[1]:.2f}% ({100*mg[0]:+.2f} to {100*mg[1]:+.2f}). Neither graph model met the development adoption gate, so the adopted pipeline is unchanged. [Exact evaluation](results/graph_cut_ring_exact.json)\")"
```
(a) In `GRAPH_CUT_EXPERIMENT.md` insert `## Published Table 3 lists` + the paragraph immediately before `## Reproduction`. (b) In `README.md` insert the paragraph as a new paragraph after line 3, prefixed `**Graph-cut challenger (not adopted).** `. Do NOT change the line-3 headline. Verify with `git diff README.md GRAPH_CUT_EXPERIMENT.md` (insertions only).

**A4 Commit (no push).**
```
git add graph_cut_ring_attention.py results/graph_cut_ring_validation.json results/graph_cut_ring_exact.json results/graph_cut_ring_paper_run.log GRAPH_CUT_EXPERIMENT.md README.md PLAN_NEXT.md
git commit -m "Evaluate graph-cut fragmentation densities on validation and the published Table 3 lists" -m "Neither the single-bond density (+2.17 pts val) nor the two-bond attention model meets the 3-point development gate; the frozen challenger is reported once on Table 3." -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```
`set9.py reverse9.py evidence9.py references/set9.ubj` must remain `??`. Never `--no-verify`.

## Phase B — next experiments (ranked by gain per effort)
Shared: molecule folds `np.array_split(np.random.default_rng(337).permutation(np.unique(keys)),3)` (same as `crossfit`); CIs via `interval(delta, keys)` and `interval(delta, keys, True)`; hits via `tied()` on val, `official()` on paper.

### B1 Label-free evidence gate for the single-bond channel (~1 h code, <20 min compute; expected +0.3–0.8 val pts)
Create `graph_cut_gate.py`. Constants `GATE = WORK/"graph_cut_gate10"`, `REPORT = RESULTS/"graph_cut_gate_validation.json"`.
1. `@njit coverage(ix, mols, top, offsets, mass, c, precursor, centers, sd, weights) -> float32[len(ix),2]`: copy the loop of `support()` in `graph_cut_evidence_audit.py` exactly (same `threshold=.1*weights[r].max()**2`, same `lower(...)`, 3·sd window, break on zero weight), but with no labels: candidate j "covers" if any strong peak matches. `out[row,0]=1` if candidate `top[row]` covers; `out[row,1]` = covering candidates / `len(mols)`.
2. `features(split)`: `_,_,valid,_=load(split)`; `_,entries,*_=likelihood8.load_data(split)`; `lib=Library(split)`; `rows,*obs=measurements(split)`; assert `len(rows)==len(valid)`; `base=incumbent(split,valid)`; `top=np.where(valid,base,-np.inf).argmax(1)`; for each `ix,ids` in entries fill `cov[ix]=coverage(np.asarray(ix),lib.index(ids),top[ix],lib.offsets,lib.mass,*obs)`; save `GATE/f"{split}_features.npz"` with `top_covers, frac_cover, peaks=(obs[4]>0).sum(1), condition=obs[0]`.
3. `cells(f)`: `tier=np.where(peaks<=2,0,np.where(peaks<=10,1,2))`; return `2*tier+(top_covers>0)` — 6 cells, fixed.
4. `validate()`: load val, `first=json.load(graph_cut_validation.json)`, `base=incumbent`, `d,_=normalized(GRAPH/"val.npy",valid,first["floor"])`, `hits=np.stack([tied(base+w*d,y) for w in GRID])`, `ung=hits[GRID.index(first["weight"])]`; assert `abs(ung.mean()-first["grouped_top1"])<1e-9`. Per fold & cell choose weight on train folds (fallback `first["weight"]`), score held fold → `oof`. Full-val `cell_weights`. Record cell counts, per-cell baseline/ungated/oof top-1, `oof_top1`, `ungated_top1`, `incumbent_top1`, `gain_vs_ungated` + `_95` + `_macro_95`, `gain_vs_incumbent` + `_95`, features sha256, graph hash. `adopt = gain_vs_ungated>=0.002 and gain_vs_ungated_95[0]>0 and macro gain>0`. Write REPORT.
5. `paper()`: assert adopt + hashes; `old=official(base,...)`, assert `old.sum(0)==[11288,14656,15721]`; ungated and gated official scores; write `results/graph_cut_gate_exact.json`.
6. CLI stages: `features-val, validate, features-paper, paper`.

Run `features-val` (STOP >60 min; check `top_covers.mean()` in (0,1), `peaks.max()<=60`), then `validate`. If adopt False: do NOT run paper; add a "Label-free gate (negative)" paragraph to `GRAPH_CUT_EXPERIMENT.md` from printed numbers; commit script + JSON as `Test a label-free evidence gate for graph-cut scores (negative)`; go to B2. If adopt True: `features-paper`, then `paper` once; commit `Gate graph-cut evidence by label-free peak coverage`.

### B2 Listwise stacker over existing channels, top-64 rerank (~½ day; expected 0 to +1.5 val pts)
`graph_cut_stack.py`, stages `build-val, validate, build-paper, paper`; `K=64, SEED=1061, OUT=WORK/"graph_cut_stack10"`.
- `design(split)`: S = incumbent + single-bond (gated if B1 adopted else `first["weight"]`, read from JSONs). `cols` = top-K of S (pad −1, mask). Per-candidate features: finalist9 incumbent & delta; fragment_likelihood, fragment_intensity, graph single, ring (each via `normalized` with recorded floor); S; rank; S−max S; each channel minus list max. Per-spectrum: `valid.sum(1)`, peaks, top_covers, frac_cover, condition. Fixed list; assert finite.
- `validate()`: same 3 folds; `xgb.train` params `{"objective":"rank:ndcg","eta":0.05,"max_depth":6,"min_child_weight":20,"subsample":0.8,"colsample_bytree":0.8,"nthread":6,"seed":SEED}`, 400 rounds, no early stopping/tuning. Final score: cols get `S.max(1)+100+margin`, others keep S. Record OOF top-1/5/20, reference top-1, gain_95, macro_95, recall@K (~0.9675), feature list. `adopt = gain>=0.003 and gain_95[0]>0 and macro>0`. Train final on all val → `references/graph_cut_stack.ubj` + sha256.
- `paper()`: assert adopt + hashes; one official run; write `results/graph_cut_stack_exact.json`.
STOP if build >60 min, memory error, or recall@K < 0.96. On fail: document negative, commit `Test a listwise stacker over graph and fragment channels (negative)`, stop. Doc caveat: val finalist9 delta is OOF, paper delta is fit on all val.

### B3 (not now): set9 / reverse9 / evidence9
Leave untracked. Re-basing set9's `select()` on finalist9 + fragment channels is a design change — ask the user first.

## Final report from the executor
A2 printout; B1/B2 validation records (adopt, gains, CIs) and any exact JSON; `git log --oneline -4`; explicit statements that nothing was pushed, no caches deleted, no Table 3 number influenced a choice. Open user decision: should the README headline (61.75%, Round 8) move to the 64.30% finalist9 + fragment baseline?
