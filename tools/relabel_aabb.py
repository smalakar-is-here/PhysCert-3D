"""User-approved relabel (2026-12-19): Track B 'iou' = AABB-IoU, 'edge_f1' = surface-area agreement ratio. Numbers unchanged."""
import shutil, os, time

BK = "/tmp/physcert3d_env/audits_overflow/pre_relabel_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
os.makedirs(BK)
shutil.copytree("manuscript", BK + "/manuscript")
for f in ("scripts/populate_latex_tables.py", "scripts/plot_paper02_figures.py"):
    shutil.copy2(f, BK + "/" + os.path.basename(f))
print("backup:", BK)

edits = [
    ("scripts/populate_latex_tables.py",
     r"Conformal features (Heuristic 4-Gate vs.\ IoU $\to$ +4-Gate",
     r"Conformal features (Heuristic 4-Gate vs.\ AABB-IoU $\to$ +4-Gate"),
    ("scripts/plot_paper02_figures.py",
     'label=f"IoU-Only Gate (AURC={rc_iou.aurc:.3f})"',
     'label=f"AABB-IoU-Only Gate (AURC={rc_iou.aurc:.3f})"'),
    ("manuscript/sections/3_theory_and_4_method.tex",
     r"contour error ($1 - \mathrm{EdgeF1}$), $\mathrm{FSVR}$, and cross-view depth/normal reprojection variance ($\sigma_{\mathrm{mv}}$).",
     r"contour error ($1 - \mathrm{EdgeF1}$), $\mathrm{FSVR}$, and cross-view depth/normal reprojection variance ($\sigma_{\mathrm{mv}}$)."
     r" On Track~B these two entries are computed in 3D against the CAD reference: $\mathrm{IoU}$ is the axis-aligned bounding-box IoU (AABB-IoU) and $\mathrm{EdgeF1}$ the surface-area agreement $\min(A,A^{*})/\max(A,A^{*})$; Track~A reports held-out silhouette IoU and contour Edge-F1."),
]
for f, old, new in edits:
    s = open(f).read()
    n = s.count(old)
    assert n == 1, (f, n)
    open(f, "w").write(s.replace(old, new))
    print("edited", f)

