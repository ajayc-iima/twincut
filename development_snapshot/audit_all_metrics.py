import json
import os

val_files = {
    'Basic fingerprint predictor': 'binned_basic_audited_full_val.json',
    'Fingerprint predictor with context': 'binned_formula_audited_full_val.json',
    'Contrastive reference, epoch 3': 'dual_epoch3_audited_full_val.json',
    'Contrastive reference, epoch 6': 'dual_epoch6_full_val.json',
    'One pass + fingerprint prior': 'onepass_prior_audited_full_val.json',
    'Four passes + fingerprint prior': 'recursive_prior_pilot_full_val.json',
    'One pass + contrastive prior': 'dual_prior_s1_s17_full_val.json',
    'Four passes + contrastive prior': 'dual_prior_r4_s17_full_val.json',
    'Multitask contrastive control': 'dual_multitask_s17_full_val.json',
    'Multitask + measured same-formula negatives': 'dual_hardnegative_s17_full_val.json',
    'Contrastive / hard-negative probability mixture': 'fusion_dual6_hardnegative_full_val.json',
    'Contrastive / one-pass probability mixture (Phase 1 Winner)': 'fusion_dual6_onepass_full_val.json',
    'Structure-only decoy prior': 'structure_prior_v2_full_val.json',
    'Nearest-neighbour prototype transfer': 'nn_transfer_full_val.json',
}

test_files = {
    'Basic fingerprint predictor': 'binned_basic_full_test.json',
    'Fingerprint predictor with context': 'binned_formula_full_test.json',
    'Contrastive reference, epoch 3': 'dual_epoch3_full_test.json',
    'Contrastive reference, epoch 6': 'dual_epoch6_full_test.json',
    'One pass + fingerprint prior': 'onepass_prior_pilot_full_test.json',
    'Four passes + fingerprint prior': None,
    'One pass + contrastive prior': 'dual_prior_s1_s17_full_test.json',
    'Four passes + contrastive prior': 'dual_prior_r4_s17_full_test.json',
    'Multitask contrastive control': 'dual_multitask_s17_full_test.json',
    'Multitask + measured same-formula negatives': 'dual_hardnegative_s17_full_test.json',
    'Contrastive / hard-negative probability mixture': 'fusion_dual6_hardnegative_full_test.json',
    'Contrastive / one-pass probability mixture (Phase 1 Winner)': 'fusion_dual6_onepass_full_test.json',
    'Structure-only decoy prior': 'structure_prior_v2_full_test.json',
    'Nearest-neighbour prototype transfer': 'nn_transfer_full_test.json',
    'Candidate rerank ensemble (Stack v2, Count-Conditional)': 'stack_v2_full_test.json'
}

print('=== EXACT TABLE AUDIT ===')
for name, tf in test_files.items():
    vf = val_files.get(name)
    val_str = 'N/A'
    val_tie_str = 'N/A'
    if vf and os.path.exists(os.path.join('results', vf)):
        vd = json.load(open(os.path.join('results', vf)))
        vs = vd.get('summary', vd)
        val_str = f"{vs.get('hit@1')*100:.2f}%"
        val_tie_str = f"{vs.get('expected_tie_hit@1')*100:.2f}%"
    elif name == 'Candidate rerank ensemble (Stack v2, Count-Conditional)':
        val_str = '41.59% (OOF)'
        val_tie_str = '41.59%'

    test_str = 'Not evaluated'
    test_tie_str = '—'
    if tf and os.path.exists(os.path.join('results', tf)):
        td = json.load(open(os.path.join('results', tf)))
        ts = td.get('summary', td)
        test_str = f"{ts.get('hit@1')*100:.2f}%"
        test_tie_str = f"{ts.get('expected_tie_hit@1')*100:.2f}%"

    print(f"| {name} | {val_str} | {val_tie_str} | {test_str} | {test_tie_str} |")
