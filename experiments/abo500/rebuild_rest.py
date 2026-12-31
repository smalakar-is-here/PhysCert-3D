"""rebuild_rest.py <acct>: new notebook for the scenes an ABO 2DGS notebook did not finish, with the live closure file (Patch #11b memory cap; same results)."""
import sys, re, json, hashlib; from pathlib import Path
a=sys.argv[1]; s=Path(f"k_abo_2dgs_{a}/run.py").read_text(encoding="utf8"); m=re.search(r"^OBJS = (\[.*\])$",s,re.M); objs=eval(m[1])
done={p.stem for p in Path(f"got/{a}_physcert3d-abo-2dgs/2dgs").glob("*.json") if (p.with_suffix(".ply")).exists()}; rest=[o for o in objs if o not in done]; assert rest
src=Path("x/src/physcert3d/geometry/closure_and_fsvr.py").read_bytes(); assert hashlib.md5(src).hexdigest()=="2bde420e5a04d4948ea020661682f113"
s=s.replace(m[0],f"OBJS = {rest!r}"); k='assert open(W + "/src/physcert3d/paradigms/runner_2dgs'; assert s.count(k)==1
s=s.replace(k,f'open(W + "/src/physcert3d/geometry/closure_and_fsvr.py", "wb").write({src!r})\nassert hashlib.md5(open(W + "/src/physcert3d/geometry/closure_and_fsvr.py", "rb").read()).hexdigest() == "2bde420e5a04d4948ea020661682f113"\n'+k)
compile(s,"run.py","exec"); d=Path(f"k_abo_2dgsr_{a}"); d.mkdir(exist_ok=True); (d/"run.py").write_text(s,encoding="utf8",newline="\n")
j=json.loads(Path(f"k_abo_2dgs_{a}/kernel-metadata.json").read_text()); j["id"]+="-r"; j["title"]+="-r"; (d/"kernel-metadata.json").write_text(json.dumps(j,indent=1)); print(a,"done",len(done),"rest",len(rest),rest)
