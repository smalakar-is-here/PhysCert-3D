# Run log of the ABO-500 attempt
2026-12-24 17:00 BST. DimMix runs (6 variants x 3 repeats) were started on uiu (repeat 0 upward) and the H200 (repeat 2 downward). Because uiu is shared and slow, all runs
except dimmix/2 (H200) and norender/0 (uiu), which had finished, were also started on Kaggle CPUs. Rule, fixed before any further result was seen: for each variant and
repeat the FIRST finished prediction file is used; later duplicates are kept but not used. Seeds, folds and code are the same everywhere.
Scores seen when this rule was written: norender/0 ALDE .3229; dimmix/2 ALDE .2832.
17:40 BST. All runs finished. First finished copy: plain/2 and dimmix/2 from the H200, norender/0 from uiu, everything else from Kaggle (dimmix/0 Kaggle about 17:30:40 against
uiu 17:31:22; plain/0 Kaggle about 17:28:50 against uiu 17:30:04; solid/2 Kaggle about 17:26 against H200 17:31:19; Kaggle times = submission time + run time).
Duplicates, kept but not used (ALDE): dimmix/0 uiu .2797 (used .2833), plain/0 uiu .3046 (used .3029), plain/2 Kaggle .3011 (used .2986), solid/2 H200 .3114 (used .3108).

22:17 BST. Test weights opened once with final_all.py score. See RESULTS_TEST.md. No further test scoring.
File transfer note: the first copy of the tuned-encoder files to uiu was truncated (t_B_1 damaged, t_B_2 missing); the comparison was stopped before any output, all six files were copied again and matched the H200 checksums.
