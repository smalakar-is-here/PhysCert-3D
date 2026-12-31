import sys, json, glob, os, csv; from multiprocessing import Pool
B = os.path.expanduser("~/physcert3d_paper2/bp/"); J = json.load(open(B + "rerun.json")); nw = int(sys.argv[1]); sys.argv = [sys.argv[0], "data/track_b_renders", "unused"]
import noise as N; from pathlib import Path; N.OUT = Path(B + "rerun")
def go(a): c, k = a; m, j = k.split("|"); o, n = j[7:].split("_VH-v4_"); return N.job((c, m, o, int(n.split("v")[0])))
if __name__ == "__main__":
    with Pool(nw) as p: R = p.map(go, J, chunksize=1)
    print("RERUN", len(R), "failed", sum(r[2] != "COMPLETED" for r in R))
    with open(B + "rerun.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["job_id", "object_id", "mesh"])
        for c, k in J: m, j = k.split("|"); w.writerow([f"{c}|{k}", j[7:].split("_VH-v4_")[0], glob.glob(f"{B}rerun/{c}/{m}/**/{j}/*.ply", recursive=True)[0]])
