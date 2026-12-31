# side_loop.sh <tag>: takes "ARM JOB" lines in order; claim directories make each job run once; starts a job only with >= 3300 MiB of GPU memory free
cd /tmp/physcert3d_env/blind; while read a j; do [ -d h200side/$a/claims/$j ] && continue
  while f=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print $2-$1}'); [ "$f" -lt 3300 ]; do sleep 60; done
  [ -d h200side/$a/claims/$j ] && continue; echo $j > h200side/one_$1.txt; bash w_side.sh $a $1 h200side/one_$1.txt < /dev/null; done < side_queue.txt; echo SIDE_LOOP_DONE
