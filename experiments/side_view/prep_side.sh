source /home/suza/physcert3d_paper2/env.sh; cd $E/blind; mkdir -p data h200side/L4 h200side/C45; [ -e data/track_b_renders ] || ln -s $P/data/track_b_renders data/track_b_renders
export PYTHONPATH=$P/src OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python - <<X
from pathlib import Path; b=Path("data/track_b_renders"); print("objects",sum(p.is_dir() for p in b.iterdir()), "extra", [p.name for p in b.iterdir() if not (p/"hemisphere_12").is_dir()][:3], "samefs", b.resolve().stat().st_dev==Path("side").stat().st_dev)
X
sed 's/os.link(q.resolve(), r \/ s \/ q.name)/os.symlink(q.resolve(), r \/ s \/ q.name)/' sideview.py > sideview_h200.py   # renders live on another disk: symlink instead of hard link
python sideview_h200.py render 2
python - <<X
import json,hashlib,numpy as np; from PIL import Image
m=json.load(open("side/manifest_extra.json"))["pix"]; bad=[p for p,h in m.items() if hashlib.sha256(np.asarray(Image.open("side/extra/"+p)).tobytes()).hexdigest()!=h]; print("PIXELS", len(m), "different", len(bad))
X
echo PREP_DONE
