# XDen-1K protocol: centre of mass, inertia, density and mass on X-ray-reconstructed objects

Written 2026-12-25 before any prediction was made or scored on XDen-1K.
What had been looked at before writing: file formats, metadata, and the label files of objects 0, 1, 10, 100-105
(density values per part and voxel counts), to understand units and alignment. No model output.

## Data
- XDen-1K, Hugging Face `zhangjxx/XDen-1K`, revision d764f7e612e55bd2783761bbc441476f3fffdfe1, CC-BY-4.0, 882 released objects.
- The reference is a **reconstruction from two X-ray views with one density per part**. It is not a measured density.
  Its mass is an integral of that reconstruction, not a weighed mass. Every claim must say so.

## Benchmarks
1. **PRISM protocol** (github.com/MEULIEN/PRISM, commit c434c273c28dea04a605108e3dce14f3bf6a6952, MIT, posted 2026-12-18,
   not peer reviewed). Its split file, registration code and metric code are used unchanged: 835 objects,
   499 development (folds 0-2), 336 confirmation (folds 3-4).
   Reported numbers on the 336 objects: uniform solid 2.88 % CoM / .111 inertia / .377 L1 / .675 density MAE;
   PRISM hybrid 2.25 / .072 / .292 / .572. Mass, five-fold cross-fit, 835 objects: MAPE 42 %, median APE 29 %, ALDE .38, MAE 76 g.
2. **XDen-1K paper, Table 4** (arXiv 2512.10668v2): CoM distance .523 / .632 / .547 cm, mass MAPE 1.174 / 1.247 / .713,
   density MAE 1.157 / 1.295 / 1.228 for NeRF2Physics / GaussianProperty / Pixie. The paper states no split, no object count,
   no formula and no input list. Our numbers may be shown next to these only with the words "not directly comparable".

## Input tracks
- **E (exterior only), the main track.** Only what can be seen from outside: renders, the outer surface, the volume it encloses.
- **S (same inputs as PRISM).** PRISM bins samples of *all* mesh surfaces, which includes hidden part boundaries.
  The XDen-1K paper says some interiors were modelled by hand from the X-rays, so these inputs can carry label information.
  Track S exists for a like-for-like comparison only.
- Never used as input in either track: part names, part labels, X-ray images, attenuation volumes, part densities, categories.

## Metrics
Primary: `com_pct` and `inertia_log` (PRISM definitions). Secondary: `l1`, `density_mae`, CoM L1 and L2 in cm, mass MAPE / median APE / ALDE.
CoM is also given for objects whose reference CoM is more than 5 % of the diagonal from the uniform one, and for those under 2 %.

## Rules
1. All design decisions use development objects only, by three-fold out-of-fold prediction with PRISM's folds.
2. The confirmation reference files are kept in a separate folder that development scripts do not read.
3. PRISM is rerun with its own code, so that errors are paired per object. Its reported numbers are shown as well.
   If the rerun is worse than reported, the reported number is the target; the paired test is then labelled "against our rerun".
4. The final model is locked with a SHA-256 of its predictions, then the confirmation set is scored once.
5. A win on a primary metric needs a lower mean than PRISM's reported number **and** a Holm-adjusted paired
   sign-flip p < .05 against the rerun (two primary metrics, main track E). Anything less is reported as "no clear difference" or "worse".
6. The uniform solid is always reported. All results, including losses, are kept.
7. No use of a confirmation object's image or mesh for fitting, including unsupervised fitting.
8. Mass uses the same five folds as PRISM and is a separate, secondary result.

## Allowed claim if rule 5 is met
"To our knowledge, the lowest reported centre-of-mass (and/or inertia) error on XDen-1K under the public PRISM split,
against an X-ray-reconstructed reference." No claim about measured centre of mass and none about universal state of the art.
