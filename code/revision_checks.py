"""Additional checks: re-derives the extra numbers of the paper (14 confirmed patterns, Table VIII, null counts) from the result files only.
Usage (from the repository root):  python code/revision_checks.py
Needs: reference_results/ (main run, 1,000-shuffle files, cond-unknown run) and reference_results_missing_income/.
To check your own rerun, point MAIN, INC, CU, MT and MJ at your result folders."""
import json, os, sys, pandas as pd, numpy as np
R = 'reference_results/'; MAIN = R + 'final_patterns_weighted.csv'
INC = 'reference_results_missing_income/final_patterns_weighted.csv'; CU = R + 'cond_unknown_final_patterns.csv'
MT = R + 'maxT_final30_1000.csv'; MJ = R + 'maxT_1000.json'
ok = True
def chk(name, got, want):
    global ok
    good = got == want; ok &= good
    print(('PASS ' if good else 'FAIL ') + name, '| derived:', got, '| paper:', want)
pair = lambda s: ' AND ' in s
inv = lambda s: ('Poor mental health days' in s) or ('General health' in s)   # the two traits close to the group definitions
main, inc, cu = pd.read_csv(MAIN), pd.read_csv(INC), pd.read_csv(CU)
mt, mj = pd.read_csv(MT), json.load(open(MJ))
conf = set(mt[mt.pass_1000].label); M, I, C = set(main.label), set(inc.label), set(cu.label)
chk('shuffles', mj['B'], 1000)
chk('confirmed (singles, pairs)', (len(conf), sum(not pair(s) for s in conf), sum(pair(s) for s in conf)), (14, 10, 4))
chk('null rate below 0.05 (%)', round(100 * mj['mean_f05'], 1), 23.8)
chk('three narrowest passes', [s.split(':')[1].strip() for s in mt[mt.pass_1000].sort_values('distance_to_cutoff').label.head(3)], ['Former smoker', 'Fair', '80+'])
chk('flipped vs 100 shuffles', mj['flipped'], ['Smoking: Never smoked AND Education: College graduate'])
nb = {s for s in conf if not inv(s)}
chk('patterns using neither built-in trait (of 30)', sum(not inv(s) for s in M), 12)
chk('confirmed that are not built in', len(nb), 5)
chk('Table VIII final patterns', (len(M), len(I), len(C)), (30, 24, 32))
chk('Table VIII main kept', (len(M & I), len(M & C)), (20, 28))
chk('Table VIII confirmed kept', (len(conf & I), len(conf & C)), (11, 13))
chk('Table VIII not built in kept', (len(nb & I), len(nb & C)), (3, 4))
chk('income run lost, new, lost pairs', (len(M - I), len(I - M), sum(pair(s) for s in M - I)), (10, 4, 6))
chk('cond-unknown run lost, new', (len(M - C), len(C - M)), (2, 4))
chk('confirmed found in all three runs', len(conf & I & C), 10)
chk('confirmed with gap >= 0.15', int((mt[mt.pass_1000].delta >= 0.15).sum()), 10)
pj = json.load(open(R + 'perm_test_1000.json'))
chk('null-count run: shuffles, real data', (pj['B'], pj['real_both']), (1000, 78))
chk('null-count run: mean Holm passes, mean passes with gap rule, max', (round(pj['mean_holm_pass'], 1), round(pj['mean_both'], 2), pj['max_both']), (43.1, 0.07, 3))
chk('null-count run: first 100 shuffles equal the old 100-shuffle run', pj['first100_identical'], True)
print('\nALL PASS' if ok else '\nSOME CHECKS FAILED'); sys.exit(0 if ok else 1)
