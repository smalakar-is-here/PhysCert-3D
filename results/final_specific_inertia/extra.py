import json, numpy as np, pandas as pd
K={"com_err_pct_L":"com","com_err_norm_rg":"rg","spd3_le_dist":"d","spd3_le_dist_raw":"dfull","tipping_abs_margin_err_mm":"tip","grasp_torque_err_nm":"tq","inertial_loss":"loss","chamfer_mm":"ch"}
S=[]
for n,pe in (("obs","final/posteval_chamfer_tipping.csv"),("truebox","posteval_old.csv")):
    P=pd.read_csv(f"spec/final/{n}/oof_accepted.csv").merge(pd.read_csv(pe)[["job_id","chamfer_mm","tipping_abs_margin_err_mm"]],on="job_id"); 
    if "views" not in P: P["views"]=P.job_id.str.extract(r"_(\d+)v_")[0].astype(int)
    A=P[P.accepted]
    for t,g in [("all30",P[P.views==30])]+[(f"30/{p}",P[(P.views==30)&(P.paradigm==p)]) for p in P.paradigm.unique()]+[("acc/all",A),("acc/30",A[A.views==30]),("acc/12",A[A.views==12])]+[(f"acc/{c}",A[A.category==c]) for c in sorted(P.category.unique())]:
        o=g.groupby("object_id")[list(K)].mean(); print(n,t,"n",len(g),"obj",g.object_id.nunique(),"pass",int((g.inertial_loss<1).sum()),"meshloss",round(g.inertial_loss.mean(),3),"medvol",round(g.volume_ratio.median(),2) if len(g) else None,{K[k]:round(float(v),3) for k,v in o.mean().items()})
    w=P[P.watertight.astype(bool)]; print(n,"vol>2 watertight",int((w.volume_ratio>2).sum()),"median vol watertight",round(w.volume_ratio.median(),2), "by par", w.groupby("paradigm").volume_ratio.median().round(2).to_dict())
P=pd.read_csv("spec/final/obs/oof_accepted.csv"); hi=P[(P.iou>=.9)&P.watertight.astype(bool)]; print("hi", hi.groupby(["paradigm","category"]).inertial_loss.agg(["size",lambda x:int((x<1).sum())]).to_string())
r=P.iloc[0]; g=P[P.accepted]; print("objects accepted", g.object_id.nunique()); print(json.load(open("spec/final/truebox/summary.json"))["fold_seed_spread"])
o=pd.read_csv("spec/final/truebox/oof_accepted.csv"); j=P.merge(o[["job_id","inertial_loss"]],on="job_id",suffixes=("","_o")); print("pass both",int(((j.inertial_loss<1)&(j.inertial_loss_o<1)).sum()),"only cad",int(((j.inertial_loss>=1)&(j.inertial_loss_o<1)).sum()),"only img",int(((j.inertial_loss<1)&(j.inertial_loss_o>=1)).sum()))
