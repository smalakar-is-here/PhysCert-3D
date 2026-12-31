# ABO-500 test result, scored once on 2026-12-24 at about 22:17 BST
Predictions locked first (sha256 586a3d61f16c16a651da6302ccf91504bda1d582f099448b92c1d401eee28e82). Recomputed with separate code: identical. All 100 official test scenes, none removed.
Values: mean [95% bootstrap interval].
| model | ADE kg | ALDE | APE | MnRE |
|---|---|---|---|---|
| best published, each from its own paper | 4.73 | .457 | .512 | .667 |
| **DimMix (selected on development data)** | **2.620 [1.890, 3.415]** | **.270 [.209, .337]** | **.334 [.232, .453]** | **.797 [.758, .835]** |
| plain head, same data | 2.713 [1.956, 3.558] | .294 [.235, .359] | .352 [.257, .469] | .777 [.738, .814] |
| DimMix trained without look-alikes >= .90 of any size | 2.825 [2.044, 3.716] | .293 [.223, .368] | .385 [.257, .542] | .788 [.746, .829] |
| tuned encoder alone, no benchmark label | 3.338 [2.448, 4.354] | .388 [.311, .469] | .557 [.380, .772] | .727 [.683, .770] |
| gradient boosting with catalogue models | 3.718 [2.738, 4.794] | .338 [.274, .410] | .422 [.298, .577] | .749 [.709, .787] |
| gradient boosting, benchmark training objects only | 3.935 [2.819, 5.206] | .379 [.299, .472] | .630 [.354, 1.014] | .733 [.690, .773] |

Without the 26 test scenes that have a near duplicate in the development set (74 scenes):
| model | ADE kg | ALDE | APE | MnRE |
|---|---|---|---|---|
| DimMix | 2.754 [1.942, 3.649] | .320 [.241, .408] | .404 [.271, .562] | .767 [.717, .813] |
| plain head | 2.936 [2.011, 3.965] | .334 [.260, .416] | .406 [.284, .560] | .753 [.705, .797] |
| DimMix without look-alikes | 3.316 [2.301, 4.467] | .354 [.267, .451] | .470 [.301, .678] | .749 [.697, .797] |
| tuned encoder alone | 2.762 [1.962, 3.663] | .358 [.275, .453] | .521 [.318, .788] | .743 [.692, .789] |

Paired differences in ALDE on the test set (post hoc, not pre-registered): DimMix minus plain -.024, 95% CI -.051 to .004, one-sided Wilcoxon p = .0075;
DimMix minus DimMix without look-alikes -.023, CI -.046 to -.001, p = .11; DimMix minus gradient boosting on benchmark objects only -.109, CI -.179 to -.040, p = .0009.

What the paper must state
1. Supervised: 400 benchmark development weights plus 31,725 other ABO products with weights (6,006 rendered). Several published rows use no weight label.
2. Inputs: 30 calibrated views in metric scale; PhysVGGT and SiPhy use one image.
3. "Best published" is taken from different papers and protocols; no published method was rerun here, and the intervals cover our error only.
4. An earlier, weaker model of ours (v3.5, ADE 32.68) was scored on the same test set before this attempt; it played no part in the design.
5. Development scores were worse (ADE 4.08, APE 1.29), mainly through one scene with an implausible label (0.227 kg for a 2.1 m object).
6. The advantage of DimMix over the plain head is small, and not significant on development data once look-alikes are removed (p = .16).
7. One benchmark, mostly furniture and household goods of one retailer.
