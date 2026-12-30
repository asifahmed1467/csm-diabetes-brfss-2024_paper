"""Same computation as perm_test.py, split into ranges so two cores can share the 1,000 shuffles.
Each worker replays the SAME random stream (seed 2026) and skips shuffles outside its range, so the shuffles
are identical to one sequential run (the first 100 equal the original 100-shuffle run).
Usage: python perm1000_worker.py LO HI TAG"""
import sys, os; sys.path.insert(0, '.')
import numpy as np, pandas as pd, time
import csm_upgrade as C, fast_rs as F
lo, hi, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
G = ["diabetes_only","diabetes_cvd","diabetes_ckd","diabetes_arthritis","diabetes_depression","diabetes_copd","diabetes_multi_2plus"]
C.CFG.update(groups=G); cfg = C.CFG; K = len(G)
df = pd.read_csv("analysis_7g.csv", low_memory=False)
for a in cfg["attrs"]: df[a] = df[a].map(C.norm_code)
g = pd.Categorical(df.mm_group, categories=G).codes
cands = C.candidates(C.build_items(df, cfg["attrs"]), 2); cache = {}
M = np.column_stack([C.mask_of(df, c, cache) for c in cands]); M = M[:, M.sum(0) >= 30]
w = df._LLCPWT.values.astype(float); st = df._STSTR.values
pi, sp, nh = F.design_arrays(st, df._PSU.values)
P, rs, p, de = F.rs1_batch(M, g, K, w, pi, sp, nh)
real = int(((C.holm(p) < .05) & (P.max(1) - P.min(1) >= .1)).sum()); print("real_both", real, "n_cands", M.shape[1], flush=True)
rng = np.random.default_rng(2026); strata_idx = [np.where(st == s)[0] for s in np.unique(st)]
out = []; t0 = time.time()
for b in range(hi):
    gp = g.copy()
    for ix in strata_idx: gp[ix] = g[rng.permutation(ix)]
    if b < lo: continue
    P, rs, p, de = F.rs1_batch(M, gp, K, w, pi, sp, nh)
    pa = C.holm(p) < .05; ga = (P.max(1) - P.min(1)) >= .1
    out.append((int(pa.sum()), int(ga.sum()), int((pa & ga).sum())))
    if (b - lo) % 5 == 4 or b == hi - 1:
        np.save(f"out1000/perm_{tag}.npy", np.array(out)); print(tag, b + 1, "of", hi, round(time.time() - t0), "s", flush=True)
print("DONE", tag, flush=True)
