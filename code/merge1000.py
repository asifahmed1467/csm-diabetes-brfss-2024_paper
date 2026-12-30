import numpy as np, pandas as pd, json
A=np.load("out1000/part_A.npz"); B=np.load("out1000/part_B.npz")
assert A['n']==500 and B['n']==500, (A['n'],B['n'])
mx=np.concatenate([A['mx'],B['mx']]); f05=np.concatenate([A['f05'],B['f05']]); f001=np.concatenate([A['f001'],B['f001']])
old=np.load("results7/maxT_null_max.npy")
print("first 100 maxima identical to the saved 100-shuffle run:", bool(np.allclose(mx[:100],old)))
fin=pd.read_csv("results7/maxT_final30.csv")  # real stats (unchanged by shuffles)
fs=fin.stat.values
crit=float(np.percentile(mx,95)); crit100=float(np.percentile(mx[:100],95))
new=fin[['label','count','delta','stat']].copy()
new['pass_100']=fin.pass_perm.values; new['p_100']=fin.p_adj_perm.values
new['p_adj_perm_1000']=[(1+(mx>=x).sum())/(1+len(mx)) for x in fs]; new['pass_1000']=fs>crit
new['distance_to_cutoff']=fs-crit
new.to_csv("out1000/maxT_final30_1000.csv",index=False)
np.save("out1000/maxT_null_max_1000.npy",mx)
npat=fin.label.str.count(" AND ")+1
R=dict(B=len(mx),crit95_1000=crit,crit95_first100=crit100,crit95_original_saved=131.10062904115267,
 mean_f05=float(f05.mean()),mean_f001=float(f001.mean()),mean_f05_first100=float(f05[:100].mean()),
 pass_1000=int((fs>crit).sum()),single_pass=int(new.pass_1000[npat==1].sum()),pairs_pass=int(new.pass_1000[npat==2].sum()),
 pass_100=int(fin.pass_perm.sum()), flipped=new[new.pass_1000!=new.pass_100].label.tolist(),
 crit_pctiles={str(q):float(np.percentile(mx,q)) for q in (90,95,97.5,99)},
 crit95_boot_CI_1000=[float(x) for x in np.percentile([np.percentile(np.random.default_rng(i).choice(mx,len(mx)),95) for i in range(2000)],[2.5,97.5])],
 crit95_boot_CI_100=[float(x) for x in np.percentile([np.percentile(np.random.default_rng(i).choice(mx[:100],100),95) for i in range(2000)],[2.5,97.5])])
json.dump(R,open("out1000/maxT_1000.json","w"),indent=1); print(json.dumps(R,indent=1))
print(new.sort_values('distance_to_cutoff')[['label','stat','pass_100','pass_1000','p_adj_perm_1000','distance_to_cutoff']].to_string())
