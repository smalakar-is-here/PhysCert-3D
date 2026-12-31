import json,os,sys,urllib.request,io,numpy as np
R="https://huggingface.co/datasets/zhangjxx/XDen-1K/resolve/d764f7e612e55bd2783761bbc441476f3fffdfe1/"
def g(p):
    f="data/"+p
    if os.path.exists(f): return open(f,"rb").read()
    return urllib.request.urlopen(R+p,timeout=60).read()
M=json.loads(g("metadata.json"));print(len(M),list(M.items())[:3])
import collections;c=collections.Counter(v["category"] for v in M.values());print(len(c),c.most_common(12),sum(v==1 for v in c.values()))
print("meta ids without data / data without meta", len(set(M)-set(map(str,range(3000)))))
import trimesh
for i in sys.argv[1:]:
    b=g(f"dataset/{i}/dense_pc.ply");k=b.index(b"end_header")+11
    P=np.frombuffer(b[k:],"<f4").reshape(-1,4);x=P[:,:3];d=P[:,3]
    print("==",i,M.get(i),"pc",len(x),x.min(0),x.max(0),"step",[np.round(np.diff(np.unique(x[:,a]))[:3],5) for a in range(3)],"uniq d",np.unique(np.round(d,4))[:8],len(np.unique(d)))
    print(json.loads(g(f"dataset/{i}/part_lac_density.json")))
    m=trimesh.load(io.BytesIO(g(f"dataset/{i}/mesh.glb")),file_type="glb")
    print("mesh bounds",m.bounds.tolist());print("graph",[(n,m.graph[n][1]) for n in list(m.graph.nodes_geometry)[:8]])
    for n,q in list(m.geometry.items())[:8]: print(n,len(q.vertices),len(q.faces),"wt",q.is_watertight,"vol",q.volume,type(q.visual).__name__,getattr(getattr(q.visual,"material",None),"baseColorTexture",None))
