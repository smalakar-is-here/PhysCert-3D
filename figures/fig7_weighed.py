"""fig7: weighed objects (ALLSIDES, YCB). (a) predicted against weighed mass, ours; (b) share of objects within a factor.  python fig7_weighed.py <locked_mass/scores.npz> <out stem>   (run on a server)"""
import sys,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.lines import Line2D as Q
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Nimbus Roman","Liberation Serif","DejaVu Serif"],"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,"mathtext.fontset":"stix"})
Z=np.load(sys.argv[1]);ds=Z["ds"].astype(str);m=Z["ln_mass"];C=dict(allsides="#1f5fa8",ycb="#c2571a");w=ds!="xden"
f,(a,b)=plt.subplots(1,2,figsize=(3.5,1.9),gridspec_kw=dict(width_ratios=[1,1.02],wspace=.46));lo,hi=np.exp(np.r_[m[w],Z["p_ours"][w]]).min()*.7*1e3,np.exp(np.r_[m[w],Z["p_ours"][w]]).max()*1.4*1e3;L=np.array([lo,hi])
a.plot(L,L,color="#444",lw=.7);[a.plot(L,L*s,color="#999",lw=.6,ls=(0,(4,3))) for s in (.5,2)]
for s,k in (("allsides","o"),("ycb","^")): q=ds==s;a.scatter(np.exp(m[q])*1e3,np.exp(Z["p_ours"][q])*1e3,s=8,marker=k,facecolors=C[s] if k=="o" else "none",edgecolors=C[s],lw=.6 if k=="^" else 0,alpha=.75 if k=="o" else 1)
a.set(xscale="log",yscale="log",xlim=L,ylim=L,xlabel="Weighed mass (g)",ylabel="Predicted mass (g)");a.set_title("(a)",loc="left",fontsize=8);t=np.geomspace(1,8,300)
for s in ("allsides","ycb"):
    q=ds==s
    for n,ls in (("ours","-"),("PRISM",(0,(3,1.5)))): e=np.exp(np.abs(Z["p_"+n][q]-m[q]));b.plot(t,[100*np.mean(e<=x) for x in t],color=C[s],lw=1.2,ls=ls);print(s,n,"ALDE %.3f"%np.log(e).mean(),"within 1.25/1.5/2 (%):",[round(100*np.mean(e<=x),1) for x in (1.25,1.5,2)])
b.set(xscale="log",xlim=(1,8),ylim=(0,101),xlabel="Factor of weighed mass",ylabel="Objects within factor (%)");b.set_xticks([1,2,4,8]);b.set_xticklabels(["1","2","4","8"]);b.minorticks_off();b.set_title("(b)",loc="left",fontsize=8)
h=[Q([],[],color=C["allsides"],marker="o",ms=2.8,lw=1.2,label="ALLSIDES, ours"),Q([],[],color=C["ycb"],marker="^",mfc="none",ms=3.2,mew=.7,lw=1.2,label="YCB, ours"),Q([],[],color=C["allsides"],lw=1.2,ls=(0,(3,1.5)),label="ALLSIDES, PRISM (b)"),Q([],[],color=C["ycb"],lw=1.2,ls=(0,(3,1.5)),label="YCB, PRISM (b)")]
f.legend(handles=h,ncol=2,frameon=False,fontsize=6.8,loc="lower center",bbox_to_anchor=(.5,.97),handlelength=2.4,columnspacing=1.6,labelspacing=.25)
f.savefig(sys.argv[2]+".pdf",bbox_inches="tight",pad_inches=.02);f.savefig(sys.argv[2]+".png",dpi=220,bbox_inches="tight",pad_inches=.02)
