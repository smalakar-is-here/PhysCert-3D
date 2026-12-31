import csv,sys,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Nimbus Roman","Liberation Serif","DejaVu Serif"],"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,"mathtext.fontset":"stix"})
A={r["scene"]:r for r in csv.DictReader(open("test_scored.csv"))}; B={r["scene"]:r for r in csv.DictReader(open("abo500_predictions.csv"))}; k=sorted(A); assert len(k)==100 and set(k)==set(B)
y=np.array([float(A[i]["true_kg"]) for i in k]); c=lambda v:np.clip(np.array(v,float),.01,100); d=c([A[i]["dimmix"] for i in k]); p=c([A[i]["plain"] for i in k]); g=c([A[i]["gb_GE"] for i in k]); v=c([B[i]["VH-v4"] for i in k])
ape=lambda q:np.mean(np.abs(q-y)/y); print("n",len(k),"APE vh %.3f dimmix %.3f plain %.3f"%(ape(v),ape(d),ape(p)),"ADE %.3f %.3f"%(np.abs(v-y).mean(),np.abs(d-y).mean()))
C={"v":"#c2571a","d":"#1f5fa8","p":"#5b8c5a","g":"#777777"}
f,(a,b)=plt.subplots(1,2,figsize=(3.5,1.9),gridspec_kw=dict(width_ratios=[1,1.02],wspace=.46)); L=np.array([.03,130])
a.plot(L,L,color="#444",lw=.7); [a.plot(L,L*s,color="#999",lw=.6,ls=(0,(4,3))) for s in(.5,2)]
a.scatter(y,v,s=9,marker="^",facecolors="none",edgecolors=C["v"],lw=.7,label="Volume $\\times$ density"); a.scatter(y,d,s=8,color=C["d"],alpha=.8,lw=0,label="DimMix")
a.set(xscale="log",yscale="log",xlim=L,ylim=L,xlabel="True mass (kg)",ylabel="Predicted mass (kg)"); a.set_title("(a)",loc="left",fontsize=8)
t=np.geomspace(1,8,300)
for q,n,h,ls,xy in((d,"DimMix","d","-",None),(p,"Plain head","p",(0,(4,1.5)),None),(g,"Boosting, 400 scenes","g",(0,(1,1)),None),(v,"Volume $\\times$ density","v","-.",None)):
    e=np.exp(np.abs(np.log(q/y))); b.plot(t,[100*np.mean(e<=x) for x in t],color=C[h],lw=1.2,ls=ls,label=n); print(n,"within 1.25/1.5/2:",[int(100*np.mean(e<=x)) for x in(1.25,1.5,2)])
b.set(xscale="log",xlim=(1,8),ylim=(0,101),xlabel="Factor of true mass",ylabel="Objects within factor (%)"); b.set_xticks([1,2,4,8]); b.set_xticklabels(["1","2","4","8"]); b.minorticks_off(); b.set_title("(b)",loc="left",fontsize=8)
from matplotlib.lines import Line2D as Q
h=[Q([],[],color=C["d"],marker="o",ms=2.8,lw=1.2,label="DimMix"),Q([],[],color=C["v"],marker="^",mfc="none",ms=3.2,mew=.7,lw=1.2,ls="-.",label="Volume $\\times$ density"),Q([],[],color=C["p"],lw=1.2,ls=(0,(4,1.5)),label="Plain head (b)"),Q([],[],color=C["g"],lw=1.2,ls=(0,(1,1)),label="Boosting, 400 scenes (b)")]
f.legend(handles=h,ncol=2,frameon=False,fontsize=6.8,loc="lower center",bbox_to_anchor=(.5,.97),handlelength=2.4,columnspacing=1.6,labelspacing=.25)
f.savefig("fig6_abo500.pdf",bbox_inches="tight",pad_inches=.02); f.savefig("fig6_abo500.png",dpi=220,bbox_inches="tight",pad_inches=.02)
