"""Same computation as maxT.py, split into ranges so two cores can share the 1000 shuffles.
Every worker replays the SAME random stream (seed 2026) and skips the shuffles outside its range,
so the shuffles are identical to a single sequential run (the first 100 equal the original 100)."""
import sys, os; sys.path.insert(0, '.')
import numpy as np, pandas as pd
import csm_upgrade as C, fast_rs as F
lo, hi, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
G = ["diabetes_only","diabetes_cvd","diabetes_ckd","diabetes_arthritis","diabetes_depression","diabetes_copd","diabetes_multi_2plus"]
C.CFG.update(groups=G); cfg = C.CFG; K = len(G)
df = pd.read_csv("analysis_7g.csv", low_memory=False)
for a in cfg["attrs"]: df[a] = df[a].map(C.norm_code)
g = pd.Categorical(df.mm_group, categories=G).codes
cands = C.candidates(C.build_items(df, cfg["attrs"]), 2); cache = {}
M = np.column_stack([C.mask_of(df, c, cache) for c in cands]); keep = M.sum(0) >= 30
M = M[:, keep]; cands = [c for c, k in zip(cands, keep) if k]
w = df._LLCPWT.values.astype(float); st = df._STSTR.values
pi, sp, nh = F.design_arrays(st, df._PSU.values)
rng = np.random.default_rng(2026); sidx = [np.where(st == s)[0] for s in np.unique(st)]
mx, f05, f001 = [], [], []
for b in range(hi):
    gp = g.copy()
    for ix in sidx: gp[ix] = g[rng.permutation(ix)]
    if b < lo: continue
    P2, rs2, p2, _ = F.rs1_batch(M, gp, K, w, pi, sp, nh)
    mx.append(rs2.max()); f05.append(float((p2 < 0.05).mean())); f001.append(float((p2 < 0.001).mean()))
    if (b - lo) % 5 == 4 or b == hi - 1:
        np.savez(f"out1000/part_{tag}.npz", lo=lo, n=len(mx), mx=np.array(mx), f05=np.array(f05), f001=np.array(f001))
        print(tag, b + 1, "of", hi, flush=True)
print("DONE", tag, flush=True)
