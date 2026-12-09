import json
import numpy as np
import torch

data = json.load(open('results/round3_test_full_test.json'))
summary = data['summary']
strata = summary['candidate_count_strata']

complete_hits = (strata['1-16']['hit1'] * strata['1-16']['spectra'] +
                 strata['17-64']['hit1'] * strata['17-64']['spectra'] +
                 strata['65-255']['hit1'] * strata['65-255']['spectra'])
complete_total = (strata['1-16']['spectra'] +
                  strata['17-64']['spectra'] +
                  strata['65-255']['spectra'])
complete_hit1 = complete_hits / complete_total
trunc_hit1 = strata['256']['hit1']

print("=== 1. STRATA & POOL AUDIT ===")
print(f"Complete Pools (<= 255): {complete_hit1 * 100:.2f}% Hit@1 ({complete_total} spectra)")
print(f"Truncated Pools (= 256): {trunc_hit1 * 100:.2f}% Hit@1 ({strata['256']['spectra']} spectra)")
print(f"Overall Test Hit@1:      {summary['hit@1'] * 100:.2f}% ({summary['spectra']} spectra)")

ref_complete_hits = (strata['1-16']['reference_hit1'] * strata['1-16']['spectra'] +
                     strata['17-64']['reference_hit1'] * strata['17-64']['spectra'] +
                     strata['65-255']['reference_hit1'] * strata['65-255']['spectra'])
ref_complete_hit1 = ref_complete_hits / complete_total
ref_trunc_hit1 = strata['256']['reference_hit1']
print(f"Baseline MIST Complete Pools: {ref_complete_hit1 * 100:.2f}%")
print(f"Baseline MIST Truncated Pools: {ref_trunc_hit1 * 100:.2f}%")
print(f"Gain on Complete Pools: {(complete_hit1 - ref_complete_hit1) * 100:+.2f} points")
print(f"Gain on Truncated Pools: {(trunc_hit1 - ref_trunc_hit1) * 100:+.2f} points")
