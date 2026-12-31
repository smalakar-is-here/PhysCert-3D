# Amendment X8 (2026-12-25, before downloading the two weighed data sets and before any confirmation prediction)

Seen so far: development results of XDen-1K. Mass, 499 development objects, three folds, mean absolute log error (ALDE): PRISM's two-stage model (its class, XDen-1K only) .409,
our kernel model without vision-language features .386, with region answers .390; region densities times volume without training .614. The paired test against PRISM is not significant there (p = .09).
Centre of mass: all our predictors level off near 2.2 %; the reference has visible errors (handles denser than blades), and PRISM's own report says that region materials from a
vision-language model did not change its result. We found the same for trees and kernels.

Addition: PRISM's mass benchmark on weighed objects becomes a further test.
1. Data: ALLSIDES (181 objects) and YCB (48 objects) with PRISM's file list, conversion code, folds and metrics. Weighed masses. No mass of these objects has been looked at.
2. Reported numbers (five-fold cross-fit): ALDE .38 / .50 / .50, MAPE 42 / 59 / 61 %, median APE 29 / 41 / 39 % for XDen-1K / ALLSIDES / YCB. PRISM is rerun with its own class (DINOv2 instead of DINOv3).
3. Our model is designed on XDen-1K development objects (and, if needed, ABO training objects) only: features, kernels, loss, prompt for the vision-language model. It is then written to a lock file
   and evaluated once with PRISM's five folds. Ridge strengths are chosen inside the training folds.
4. The frozen vision-language model may also be asked for the mass directly (renders, photograph where the data set has one, metric size; never the object's name, file name or label).
   YCB objects and their weights are public since 2015, so the model may have seen them; YCB is reported with that warning and is not used alone for a claim.
5. Tests: paired sign flip on the absolute log error against the PRISM rerun, Holm over the three data sets. A win needs a lower ALDE than PRISM's reported number and an adjusted p < .05.
