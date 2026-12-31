"""workspace: table of the weighed-object test from results/mass/RESULT.json (written by mass2.py score) -> <out>/tab_weighed.tex and a plain list of every number used in the text
 python fill_weighed.py <RESULT.json> <out dir>"""
import json,sys
R=json.load(open(sys.argv[1]));O=sys.argv[2];S=("allsides","ycb","xden");S0=R["stats"];REP=R["reported_by_PRISM"]
f=lambda d:"%.2f & %.0f & %.0f"%(d["alde"],d["median_ape"],d["mae_g"])
rows=[("PRISM, reported",{s:REP[s] for s in S}),("PRISM, rerun",{s:S0[s]["PRISM"] for s in S}),("Answers of the VLM, untrained",{s:S0[s]["untrained"] for s in S})]
if "no_vlm" in S0["ycb"]: rows.append(("Ours without the VLM",{s:S0[s]["no_vlm"] for s in S}))
rows.append((r"\textbf{Ours}",{s:S0[s]["ours"] for s in S}))
n={t["set"]:t["n"] for t in R["tests"]}
L=[" & ".join([k]+[f(d[s]) for s in S])+r" \\" for k,d in rows];L.insert(2,r"\midrule")
T=r"""\begin{table*}[t]
\centering
\caption{\textbf{Mass of scanned objects}, five-fold prediction with the public folds of PRISM. ALDE: mean absolute log error. Med.: median absolute percentage error. MAE in grams. ALLSIDES and YCB masses were weighed. XDen-1K masses are integrals over a density reconstructed from X-ray views. The two PRISM rows differ in the image encoder.}
\label{tab:weighed}
\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{lccccccccc}
\toprule
 & \multicolumn{3}{c}{\textbf{ALLSIDES} (%d, weighed)} & \multicolumn{3}{c}{\textbf{YCB} (%d, weighed)} & \multicolumn{3}{c}{\textbf{XDen-1K} (%d, X-ray)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
\textbf{Method} & ALDE & Med.\,(\%%) & MAE & ALDE & Med.\,(\%%) & MAE & ALDE & Med.\,(\%%) & MAE \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
"""%(n["allsides"],n["ycb"],n["xden"],"\n".join(L))
open(O+"/tab_weighed.tex","w",encoding="utf8",newline="\n").write(T);print(T)
for t in R["tests"]: print({k:(round(v,4) if isinstance(v,float) else v) for k,v in t.items()})
