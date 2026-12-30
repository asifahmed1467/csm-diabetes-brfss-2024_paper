import numpy as np, pandas as pd, json
A=np.load("out1000/perm_PA.npy"); B=np.load("out1000/perm_PB.npy"); assert len(A)==500 and len(B)==500,(len(A),len(B))
r=pd.DataFrame(np.vstack([A,B]),columns=["holm_pass","gap_pass","both"])
old=pd.read_csv("results7/perm_test_runs.csv")
same=bool((r.iloc[:100].values==old.values).all()); print("first 100 shuffles identical to the saved 100-shuffle run:",same)
oldj=json.load(open("results7/perm_test.json"))
R=dict(real_both=oldj["real_both"],B=len(r),shuffles_with_any_pattern=int((r.both>0).sum()),max_both=int(r.both.max()),mean_both=float(r.both.mean()),
 max_holm_pass=int(r.holm_pass.max()),mean_holm_pass=float(r.holm_pass.mean()),mean_gap_pass=float(r.gap_pass.mean()),first100_identical=same)
json.dump(R,open("out1000/perm_test_1000.json","w"),indent=1); r.to_csv("out1000/perm_test_runs_1000.csv",index=False)
print(json.dumps(R,indent=1)); print("old 100-shuffle:",oldj)
