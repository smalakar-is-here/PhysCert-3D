"""figs.py: figures 1 and 5 of manuscript v3.3 from the saved results. Run in ~/physcert3d_paper2/obs."""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from pathlib import Path
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": .7, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left"})
B, G, O, X = "#0072B2", "#009E73", "#D55E00", "#8A8A8A"
n = pd.read_csv("spec/final/obs/oof_accepted.csv"); o = pd.read_csv("spec/final/truebox/oof_accepted.csv")
T = pd.DataFrame([json.loads(p.read_text())["row"] | {"job_id": p.stem} for p in Path("../blind/vh_table/rows").glob("*.json")]); assert len(T) == 90
q = pd.read_csv("spec/table_out.csv").set_index("job_id").loc[T.job_id]; T["inertial_loss"] = np.minimum(1, np.maximum(q.com_pct / 5, q.specific / .25)).to_numpy()
V = pd.read_csv("../blind/side/vh_scores.csv"); V = V[V.arm == "L4"].rename(columns=dict(vol_ratio="volume_ratio")); V["paradigm"] = "VH-v4"; V["category"] = V.cat.map(dict(tool="thin_elongated_tool", multi="multi_material_assembly", shell="hollow_shell")); assert len(V) == 90
D = {"CAD box": (o, X), "Images": (n, O), "+ table": (T, B), "+ level views": (V, G)}
# ---------------------------------------------------------------- figure 1
f, a = plt.subplots(1, 3, figsize=(7.7, 2.25), gridspec_kw=dict(width_ratios=[1.3, 1.05, 1.6], wspace=.5))
x = a[0]; r, t, ph = 1., .16, np.radians(20); H = r * np.tan(ph)
x.fill([-r, r, 0], [t, t, t + H], color=O, alpha=.3, lw=0); x.fill([-r, r, 0], [0, 0, -H], color=O, alpha=.3, lw=0); x.fill([-r, r, r, -r], [0, 0, t, t], color="#444444", lw=0)
x.axhline(0, color=B, lw=1, ls="--", zorder=0); x.text(2.5, -.08, "table", color=B, ha="right", va="top")
for e in (20, 38, 56, 72):
    q = np.radians(e); c = 1.85 * np.array([np.cos(q), np.sin(q)]); x.plot(*(np.c_[c * .62, c]), color="#666666", lw=.7); x.plot(*c, marker="s", ms=4, color="black")
x.text(1.15, 2.06, "cameras, 20° to 72°", ha="center", va="center"); c = (1.85, t / 2); c = (2.35, t / 2); x.plot([1.45, 2.35], [t / 2] * 2, color=G, lw=.7); x.plot(*c, marker="s", ms=4, color=G); x.text(2.5, .28, "level\nview", color=G, ha="center", va="bottom", linespacing=.9); x.annotate("volume they\ncannot\nremove", (-.3, t + .16), (-1.95, .75), color=O, arrowprops=dict(arrowstyle="-", color=O, lw=.7)); x.annotate("true object", (-.55, t / 2), (-1.95, -.72), arrowprops=dict(arrowstyle="-", color="#444444", lw=.7))
x.set(xlim=(-2, 2.8), ylim=(-.85, 2.2), aspect="equal"); x.axis("off"); x.set_title("(a) Height is not bounded")
par = ["VH-v4", "NeuS-facto", "2DGS-Closed"]; lab = ["Visual hull", "NeuS", "2DGS"]
x = a[1]; cats = ["thin_elongated_tool", "multi_material_assembly", "hollow_shell"]
for i, (k, (d, c)) in enumerate(D.items()):
    for j, q in enumerate(cats):
        e = d[(d.category == q) & (d.paradigm == "VH-v4")].volume_ratio; l, m, h = np.percentile(e, [25, 50, 75]); y = -j - (i - 1.5) * .19; x.plot([l, h], [y, y], color=c, lw=2.2, solid_capstyle="butt", label=k if j == 0 else None); x.plot(m, y, "o", color=c, ms=4, mec="white", mew=.5)
x.axvline(1, color="black", lw=.7, ls=":"); x.set_xscale("log"); x.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"]); x.minorticks_off(); x.set_yticks([0, -1, -2], ["Thin\ntools", "Multi-\nmaterial", "Hollow\nshells"]); x.set_ylim(-2.45, 1.25); x.set_xlabel("Volume / true volume (visual hull)"); x.set_title("(b) Volume is inflated"); x.legend(frameon=False, loc="upper right", handlelength=1, fontsize=6.6, borderaxespad=0, labelspacing=.25)
x = a[2]; J = {k: json.load(open(f"spec/final/{k}/summary.json")) for k in ("truebox", "cadref", "obs")}; w = .36
for i, (k, l) in enumerate((("truebox", "CAD box,\nCAD\nfeatures"), ("cadref", "Image box,\nCAD\nfeatures"), ("obs", "Images\nonly"))):
    for s, v, c, m in ((-1, J[k]["meta"]["full_auroc"], B, "AUROC"), (1, J[k]["mean_loss_accepted"], O, "mean loss, accepted")): x.bar(i + s * w / 2, v, w * .94, color=c, label=m if i == 0 else None); x.text(i + s * w / 2, v + .015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4)
    x.plot([], [])
x.set_xticks(range(3), ["CAD +\nCAD", "images +\nCAD", "images +\nimages"]); x.set_xlabel("Source of box + source of features"); x.set_ylim(0, 1.32); x.set_yticks([0, .5, 1]); x.legend(frameon=False, loc="upper right", ncol=2, handlelength=.8, columnspacing=.7, fontsize=6.4, borderaxespad=0); x.set_title("(c) What the certificate sees")
f.savefig("spec/final/fig1_v33.pdf", bbox_inches="tight", pad_inches=.02); f.savefig("spec/final/fig1_v33.png", dpi=170, bbox_inches="tight")
