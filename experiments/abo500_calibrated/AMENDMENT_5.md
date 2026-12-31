# Amendment 5, 2026-12-24, written after the development scores of DimMix and its ablations, before any test score
LEAKAGE STRESS TEST. The training data exclude the 500 benchmark products, their listed variants, and look-alikes of the same size. Look-alikes of a DIFFERENT size remain:
2,542 of 31,725 products (2,425 with a render) have an image similarity (DINOv2 cosine) of at least .90 to some benchmark scene; 5,816 (4,749) have at least .80.
DimMix is retrained without them, at both thresholds, same 3 repeats, and the plain head at .90. The filter uses images only, no weights.
These runs are robustness checks. They are reported whatever they show and are not candidates for selection. The final model is also refitted at .90 and its test
score is reported next to the main one, from predictions hashed at the same time as the main predictions, so that the test labels are still opened only once.

Addition, same day, after seeing the .80 runs (ALDE .3373, .3435, .3305; ADE 5.00, 4.90, 4.87): the filter also removes 79% of the renders, so a control was added that removes
the same number of products with and without a render AT RANDOM (.80 counts, random seeds 0-2 for repeats 0-2). It separates "less data" from "no look-alikes".
