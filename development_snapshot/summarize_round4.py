import json

d = json.load(open("results/duel4_exact.json"))
p = json.load(open("results/gemini_prior4_exact.json"))
s = json.load(open("results/duel4_swapped.json"))

try:
    c = json.load(open("results/duel4_combined.json"))
    has_combined = True
except FileNotFoundError:
    has_combined = False

print("=" * 70)
print("ROUND 4 RESULTS ON EXACT PUBLISHED CANDIDATE POOL (Table 3)")
print("=" * 70)

print(f"\nRound 3 Frozen Neural Ranker:")
print(f"  Hit@1: {d['previous'][1]*100:.2f}%  Hit@5: {d['previous'][2]*100:.2f}%  Hit@20: {d['previous'][3]*100:.2f}%")

print(f"\n+ Spectral Duel Comparison (weight={d['weight']}):")
print(f"  Hit@1: {d['duel'][1]*100:.2f}%  Hit@5: {d['duel'][2]*100:.2f}%  Hit@20: {d['duel'][3]*100:.2f}%")
print(f"  Extra correct: +{d['extra_correct']}")
print(f"  Paired 95% CI: [{d['paired_gain95'][0]*100:+.2f}, {d['paired_gain95'][1]*100:+.2f}] pp")

print(f"\n+ Candidate Typicality Prior (weights={p['weights']}):")
print(f"  Hit@1: {p['new'][0]*100:.2f}%  Hit@5: {p['new'][1]*100:.2f}%  Hit@20: {p['new'][2]*100:.2f}%")
print(f"  Extra correct: +{p['extra_correct']}")
print(f"  Uniform-tie Hit@1: {p['uniform']*100:.2f}%")
print(f"  Paired 95% CI: [{p['paired_gain95'][0]*100:+.2f}, {p['paired_gain95'][1]*100:+.2f}] pp")

if has_combined:
    print(f"\n+ Both Corrections Combined (exploratory):")
    print(f"  Hit@1: {c['duel'][1]*100:.2f}%  Hit@5: {c['duel'][2]*100:.2f}%  Hit@20: {c['duel'][3]*100:.2f}%")
    print(f"  Extra correct vs R3: +{c['extra_correct']}")
    print(f"  Paired 95% CI: [{c['paired_gain95'][0]*100:+.2f}, {c['paired_gain95'][1]*100:+.2f}] pp")

print(f"\nSpectrum-Swapped Control (spectral duel with donor spectrum):")
print(f"  Hit@1: {s['duel'][1]*100:.2f}%  Hit@5: {s['duel'][2]*100:.2f}%  Hit@20: {s['duel'][3]*100:.2f}%")
print(f"  Extra correct: +{s['extra_correct']}")
print(f"  Paired 95% CI: [{s['paired_gain95'][0]*100:+.2f}, {s['paired_gain95'][1]*100:+.2f}] pp")

print("\n" + "=" * 70)
print("CONTROLS")
ctrl = json.load(open("results/gemini_streamed_controls.json"))
print(f"  Round 3 intact: {ctrl['intact']*100:.2f}%")
print(f"  Drop whitening: {ctrl['drop_whitening']*100:.2f}%")
print(f"  Shuffle candidate evidence: {ctrl['shuffle_candidate_evidence']*100:.2f}%")
