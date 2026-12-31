# Development results (400 scenes, grouped 5-fold, 10 repeats). NOT test results.
| step | best model | ADE kg | ALDE | APE | MnRE |
|---|---|---|---|---|---|
| benchmark objects only (geometry + image features) | gradient boosting G+E | 5.627 | .4273 | .920 | .7027 |
| + catalogue models X | gradient boosting G+E+X | 5.111 | .3729 | 1.024 | .7290 |
Diagnosis (development only, mean of 10 repeats, G+E+X): one scene, B07BG69MRW (hull 2.1 x 1.2 x 2.1 m, listed weight 0.227 kg, predicted 55.9 kg), contributes about .61 of the APE.
Its label is very probably wrong. It is KEPT in training and in every reported development score. No development or test scene is removed.
Errors fixed before any affected score existed: xmodel.py dtype, dimmix.py width of the catalogue shape vector (13 -> 12).

## Three-repeat comparison (compare.py; the same 3 repeats for every candidate)
| model | ADE kg | ALDE | APE | MnRE |
|---|---|---|---|---|
| DimMix (selected so far) | 4.075 | .2875 | 1.294 | .7841 |
| mean of DimMix and gb G+T (preview, 1 of 3 tuned encoders) | 3.899 | .2898 | 1.146 | .7845 |
| DimMix without the size branch | 4.044 | .2893 | 1.322 | .7835 |
| plain head | 4.215 | .3030 | 1.402 | .7749 |
| solid law only | 4.359 | .3108 | 1.430 | .7697 |
| DimMix without photos | 4.142 | .3127 | 1.305 | .7688 |
| DimMix without renders | 4.882 | .3273 | 1.426 | .7583 |
| gb G+T (preview, 1 tuned encoder) | 4.422 | .3337 | 1.070 | .7576 |
| tuned encoder alone, no benchmark label used (preview, 1 encoder) | 4.164 | .3416 | 1.114 | .7536 |
| gb G+E+X | 5.143 | .3760 | 1.056 | .7276 |
| DimMix without look-alikes >= .80 of any size (AMENDMENT_5, repeats 0-2) | 4.923 | .3371 | 1.376 | .7506 |
DimMix against plain: Holm p = .0043; against solid: Holm p = .0015. Qwen3-VL answers (Q) do not help: gb G+E+Q+X .3731 against gb G+E+X .3729 over 10 repeats.

## Leakage stress test (AMENDMENT_5; DimMix, 3 repeats, development)
| training products removed | renders left | ADE kg | ALDE | APE | MnRE |
|---|---|---|---|---|---|
| none beyond Amendment 1 | 6,006 | 4.075 | .2875 | 1.294 | .7841 |
| look-alikes >= .90, any size | 3,581 | 4.609 | .3127 | 1.416 | .7662 |
| look-alikes >= .80, any size | 1,257 | 4.923 | .3371 | 1.376 | .7506 |
| the same number as >= .80, at random | 1,257 | 4.584 | .3163 | 1.325 | .7649 |
Plain head without look-alikes >= .90: ADE 4.630, ALDE .3201, APE 1.428, MnRE .7642. DimMix is then no longer significantly better (difference -.0074, 95% CI -.0206 to .0061, p = .16).
Of the ALDE increase at .80 (.0496), .0288 also appears with random removal (less data) and .0208 (95% CI .0080 to .0341, p = .025) is specific to look-alikes. Random removal
still leaves about 2,000 of the 5,816 look-alikes in, so the look-alike part may be underestimated.
