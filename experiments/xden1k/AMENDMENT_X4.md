# Amendment X4 (2026-12-25, after first development results, before any prediction or score on the confirmation objects)

What had been seen when this was written (499 development objects, three-fold out-of-fold; CoM error % / inertia_log / L1):
uniform 2.775 / .1090 / .380; VoMP zero-shot 2.878 / .1109 / .387; our track E trees (three seeds) 2.305 / .0895 / .348;
our geometry-only trees with 10 exterior descriptors 2.466 / .0956 / .358 and with PRISM's 28 whole-mesh descriptors 2.458 / .0830 / .307 (one seed);
one network fold without pre-training 2.451 (uniform 2.909 on that fold).
PRISM's published development numbers for its tree member: 2.247 / .0790 / .300 (geometry only 2.432 / .0822 / .305).

Finding: PRISM's 28 descriptors contain the area and signed volume of hidden mesh surfaces. They tell hollow from solid objects and account for most of
its inertia and L1 advantage over an exterior-only model. A comparison of methods therefore needs equal inputs.

Changes
1. Track S (the same inputs as PRISM: all mesh surfaces, the 28 descriptors, renders) becomes a second confirmatory comparison, next to track E.
   One final model per track is locked. Rule 5 is unchanged, but Holm's correction now covers four tests (two primary metrics in two tracks).
2. Track E is also compared with PRISM, and any table that shows it says that PRISM had more input.
3. Surface information in track S is limited to PRISM's own processed files (`grid.npz`, `descriptors.npz`). Mesh node names, part names and part files are not read.
4. The final model of each track may be a geometric mean of networks and boosted trees. Members and seeds are fixed from development results only.
5. If a track does not meet rule 5, the paper says so, and the claim for that track is dropped.
