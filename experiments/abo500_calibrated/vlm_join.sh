# H200: when the scenes still missing are all covered by the Kaggle answers, copy those in and stop vlm_batch.py (AMENDMENT_4 A: an H200 answer always wins)
cd /tmp/physcert3d_env/vlm
while true; do
  m=$(comm -23 <(ls geo | sort) <(ls out_b | sort)); r=$(comm -23 <(echo "$m") <(ls out_k | sort) | grep -c json)
  [ "$r" = 0 ] && break; sleep 10
done
for p in $(pgrep -u suza python); do case "$(ps -o args= -p $p)" in */python\ -u\ vlm_batch.py\ .\ out_b*) kill $p; echo stopped $p;; esac; done; sleep 3
for f in $m; do [ -f out_b/$f ] || cp out_k/$f out_b/$f; done; echo "JOINED $(echo $m | wc -w) from Kaggle, total $(ls out_b | wc -l)"
