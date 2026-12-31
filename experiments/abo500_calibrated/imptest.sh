E=/tmp/physcert3d_env; cd $E/vlm; [ -d lib/bitsandbytes ] || $E/py310/bin/python -m pip install -q --target lib bitsandbytes==0.45.5 --no-deps
PYTHONPATH=$E/vlm/lib $E/py310/bin/python -c "
import transformers,bitsandbytes,huggingface_hub as h;print(transformers.__version__,bitsandbytes.__version__,h.__version__)
from transformers import Qwen3VLForConditionalGeneration as Q;print(Q.__name__,'IMPORT_OK')"
