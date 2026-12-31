import sys, numpy as np, pandas as pd, trimesh
sys.path.insert(0,"/home/suza/physcert3d_paper2/src")
from physcert3d.data.track_b_cad_generator import TrackBCADGenerator
from physcert3d.physics.inertia_and_robotics import compute_polyhedral_inertia
p=pd.read_csv("/home/suza/physcert3d_paper2/results/full_sweep_h200/posteval_chamfer_tipping.csv")
s=pd.read_csv("/home/suza/physcert3d_paper2/results/full_sweep_h200/full_sweep_metrics.csv").set_index("job_id")
g=TrackBCADGenerator(); cat={}
p=p[p.watertight.astype(bool)]
d=[]
for _,r in p.iterrows():
    o=cat.setdefault(r.object_id, g.build_object(r.object_id))
    m=trimesh.load(r.mesh_path, process=False, force="mesh")
    c=np.asarray(compute_polyhedral_inertia(np.asarray(m.vertices,float),np.asarray(m.faces,np.int64),density=1000.0).com)
    d.append(abs(1000*np.linalg.norm(c-np.asarray(o.physics.com_m))-float(s.loc[r.job_id,"com_err_mm"])))
d=np.array(d); print("watertight rows checked", len(d), "max |dCoM err| mm", np.nanmax(d), "n > 1e-6 mm:", int((d>1e-6).sum()))
