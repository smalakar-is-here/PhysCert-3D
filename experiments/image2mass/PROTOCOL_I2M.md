# Protocol: image2mass Household test set (written 2026-12-25, 17:25, before any weight of this set was opened)

**What has been seen.** The paper (Standley et al., CoRL 2017), the file names (which contain the object names), the public object sizes and a few printed predictions of the image2mass model (predictions.txt of the authors'
repository). The spreadsheet with the true weights has not been opened. No own prediction exists.

**Data.** 56 household objects, weighed and measured by the authors, 423 photos on white background (repository tstandley/image2mass; 422 printed predictions of their shape-aware model).
The Amazon part of image2mass needs a signed data agreement; it is not downloaded and not used.

**Published values to compare with** (their Table 1, single photo with object size): shape-aware model mALDE .465 +- .040, mAPE .685, mMnRE .675, q .766; mean over all photos of an object: mALDE .437 +- .110.
Median of four trained people .459; average of the four people .323 (56 objects).

**Training and model choice** use the ABO catalog only (31,725 products with a photo, listed size and listed weight; already used in this project; CC BY 4.0). Model choice by grouped five-fold ALDE on ABO products
(groups: same model, brand variants or near-duplicate photos), restricted to products no larger than 60 cm and no heavier than 7 kg. Parts that may enter:
1. DimMix on photo embeddings and size (volume, area and length laws from the size box), trained on all catalog products;
2. weight answers of the frozen vision-language model Qwen3.6-35B-A3B (one photo and the size; two wordings; never a file name, title, brand field or label) for a random sample of catalog products, capped per product type;
3. the kernel model of the weighed-object experiment (mass2.py: least absolute log error, linear and Gaussian kernels over answers, embedding, size, words, and the DimMix prediction).
No result on the household set is used for a choice.

**Test.** One photo gives one prediction; the multi-photo prediction of an object is the mean of its log predictions. Predictions are written and hashed first; then the weights are opened and scored once.
Primary: mALDE over the photos that have a printed prediction of the shape-aware model, paired with those predictions; sign-flip test over the 56 objects on the mean difference per object (two-sided, 200,000 draws).
Secondary: mALDE of the multi-photo prediction against the multi-photo mean of the printed predictions, same test. Holm over the two.
A win needs a value below the published one (.465 and .437) and an adjusted p below .05. Whether the printed predictions reproduce .465 is reported.

**To be stated in any case.** The model is supervised with weights of other products; the vision-language model may have seen photos of this kind of object; it is much larger than the 2017 model; the set is small.

## Addition 1 (2026-12-25, 20:20, before any answer was compared with a weight, catalog or household, and before the household weights were opened)
A third reading is collected after the two wordings: the first wording once more with random sampling (temperature 0.7, seed 1), for all household photos and catalog products. In the scanned-object experiment such a reading lowered the
development error. Which readings enter the final model (first; first and second; all three) and how many candidates are averaged (one, three or five) is decided by the nested five-fold ALDE on the catalog sample alone.
The household photo embeddings are computed on a Kaggle CPU with the same encoders, because the uiu job is slow; the first complete copy is used.

## Addition 2 (2026-12-25, 23:24, before the lock and before the household weights were opened): correction of the inner folds
The protocol asks for grouped folds in every choice. The outer folds were grouped, but the inner folds that rank the candidates and set the ridge strength were random (function krr of mass2.py). In the catalog sample 1,051 of 2,500 products share
a group (same model, brand variant or near-duplicate photo) with another one, so the inner error was too low for candidates with the image kernel. l1_i2m.py now uses the outer folds of the training products as inner folds; no group is split.
Seen before the correction, catalog only: first wording, nested ALDE .459 / .448 / .449 (best one / three / five), DimMix alone .437; both wordings, best one .452, run then stopped. The old script is kept as l1_i2m_random_inner.py.
The candidates, the ridge values, the rule for readings and number of averaged candidates, the test and the definition of a win are unchanged. If a smaller number of readings or candidates has the same ALDE to three decimals, the smaller one is taken.

## Note (2026-12-26, 00:28, before the lock): checks of the script
The lock and the scoring were rehearsed with made-up weights (rehearse_i2m.py); 422 photos and 56 objects are paired. The candidate fits of the lock now run in parallel (l1_i2m.py, old version l1_i2m_serial_lock.py); the predictions are identical to
those of the first rehearsal (rehearse2_i2m.py). Corrected catalog results so far, nested ALDE (best one / three / five): first wording .434 / .433 / .440; both wordings .429 / .430 / .434; DimMix alone .437.

## Addition 3 (2026-12-26, 00:47, before the lock, before the household weights were opened, and before any catalog result with the third reading was seen): numbers without field names
In the third reading (random sampling) the model often leaves out the field names, for example `"solid", 170, 230, 200`. The parser used so far found no weight in 819 of 2,500 catalog and 152 of 423 household answers (first reading 3 and 7, second 6 and 1).
reparse_i2m.py also accepts field names without quotation marks, and three final numbers in the order asked (low, high, weight) if low <= weight <= high. The rules were written from the format of the answers only.
On answers that both can read, old and new rules agree (1,952 of 1,952; 1,947 of 1,947). 306 catalog and 54 household answers stay unreadable, mostly because they were cut off; there the other readings stand in, as in the scanned-object experiment.
The new values are used as reading pr_0 in place of ps_0. The first two readings are unchanged. A catalog test with the old parsing had been started; it was stopped before it printed a result of a model, and its log was not read.

## Outcome of the model choice (2026-12-26, 01:05, before the lock and before the household weights were opened)
Nested five-fold ALDE on the 2,500 catalog products (best one / three / five): first reading .434 / .433 / .440; first and second .429 / .430 / .434; all three .433 / .431 / .436. DimMix alone .437, mean of the answers alone .641 to .667.
By the rule of Addition 1 the final model uses the first and second reading and the single best candidate (spec_i2m.json). The third reading is not used.

## Outcome (scored once, 2026-12-26 01:19 by the uiu clock; lock 01:17, weights opened 01:19): NO WIN
| 56 weighed objects, 422 photos | one photo: ALDE | all photos of an object: ALDE |
|---|---|---|
| image2mass, printed predictions | .466 (published .465, reproduced) | .442 (published .437) |
| ours (locked) | .455, difference -.006 [-.136, .118] per object, p = .93 | .429, difference -.013 [-.146, .117], p = .85 |
| ours without the photo answers | .517 | .486 |
| DimMix alone | .502 | .473 |
| photo answers alone, no training | .433 | .358 |

Holm-adjusted p = 1 for both tests. No improvement may be claimed on this set. The set is used up: no changed model is scored on it again.
After the score, unplanned (after_i2m.py, results/after_i2m.log): our model puts light objects too high (toy brick x5.7, plate x5.3, toy brick x4.7, wooden spoon x3.4). The photo answers lower our error (.486 to .429, lower on 37 of 56, p < .001).
The untrained answers averaged over the photos are lower than image2mass on 29 of 56 objects only (p = .21), so they do not support a claim either. Four people: .450 to .500 each, mean of their logs .330.
