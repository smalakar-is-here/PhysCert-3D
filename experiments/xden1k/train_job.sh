# waits for the features, then runs the queue of development experiments one after another
cd /home/suza/physcert3d_paper2/xden; export PYTHONPATH=/tmp/physcert3d_env/vlm/lib; PY=/tmp/physcert3d_env/py310/bin/python
mkdir -p runs; while IFS= read -r l <&3; do [ -z "$l" ] && continue; n=${l%% *}; [ -f runs/$n/oof.npz ] && continue; echo "START $l $(date +%T)"; $PY -u train40.py $l > runs/$n.log 2>&1; echo "END $n rc=$? $(date +%T)"; done 3< queue.txt
echo QUEUE_DONE
