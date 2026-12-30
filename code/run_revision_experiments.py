"""Runs the experiments added in the revision: 1,000-shuffle max-statistic test and 1,000-shuffle null counts.
Usage (from the work folder that holds analysis_7g.csv, results7/ and the scripts):
    python run_revision_experiments.py [B]        B = number of shuffles, default 1000 (about 2 h on 2 cores)
For a quick test use B=20 (the numbers then differ on purpose). Seed 2026, same shuffles as the paper run."""
import subprocess, sys, os
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
H = B // 2
os.makedirs("out1000", exist_ok=True)
def par(cmds):
    ps = [subprocess.Popen([sys.executable] + c) for c in cmds]
    for p in ps:
        if p.wait(): raise SystemExit("failed: %s" % p.args)
par([["maxT1000_worker.py", "0", str(H), "A"], ["maxT1000_worker.py", str(H), str(B), "B"]])
par([["perm1000_worker.py", "0", str(H), "PA"], ["perm1000_worker.py", str(H), str(B), "PB"]])
if B == 1000:
    par([["merge1000.py"], ["merge_perm1000.py"]])
    print("Merged. Results: out1000/maxT_1000.json, out1000/maxT_final30_1000.csv, out1000/perm_test_1000.json")
else:
    print("B != 1000: workers finished (partial files in out1000/); the merge step is skipped on purpose.")
