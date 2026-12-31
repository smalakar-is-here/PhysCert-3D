import gzip,struct,sys,json,numpy as np
def nii(p):
    b=gzip.open(p).read();dim=struct.unpack("<8h",b[40:56]);dt=struct.unpack("<h",b[70:72])[0];pix=struct.unpack("<8f",b[76:108]);off=int(struct.unpack("<f",b[108:112])[0]);sl,ic=struct.unpack("<2f",b[112:120])
    T={2:"u1",4:"<i2",8:"<i4",16:"<f4",64:"<f8",512:"<u2"}[dt];s=dim[1:1+dim[0]];a=np.frombuffer(b,T,int(np.prod(s)),off).reshape(s,order="F");aff=np.frombuffer(b[280:328],"<f4").reshape(3,4)
    return a,pix[1:4],aff,(sl,ic)
M=json.load(open("data/metadata.json")) if __import__("os").path.exists("data/metadata.json") else {}
for i in sys.argv[1:]:
    D=f"data/dataset/{i}/";a,p,f,s=nii(D+"optimized_lac.nii.gz");nz=a>0
    b=open(D+"dense_pc.ply","rb").read();k=b.index(b"end_header")+11;P=np.frombuffer(b[k:],"<f4").reshape(-1,4)
    J=json.load(open(D+"part_lac_density.json"))
    print("==",i,"vol",a.shape,a.dtype,"pix",np.round(p,4),"scl",s,"nonzero",int(nz.sum()),"bbox",[(int(q.min()),int(q.max())) for q in np.nonzero(nz)] if nz.any() else None)
    u,c=np.unique(np.round(a[nz],5),return_counts=True);o=np.argsort(-c)[:6];print("  vol values",[(float(u[j]),int(c[j])) for j in o],"n",len(u))
    print("  aff",np.round(f,4).tolist());u,c=np.unique(np.round(P[:,3],4),return_counts=True);print("  pc values",dict(zip(u.tolist(),c.tolist())));print("  parts",{k:(v["LAC"],v["Density"]) for k,v in J.items()})
    if i in sys.argv[1:4]:
        for n in("lat","pa"):
            x=nii(D+n+".nii.gz");print("  ",n,x[0].shape,x[0].dtype,np.round(x[1],4),float(x[0].min()),float(x[0].max()))
