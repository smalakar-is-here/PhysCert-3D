# Method notes for the XDen-1K part (working notes, 2026-12-25; numbers are added only after they exist)

## 1. Integral kernel regression (code: ikr.py)
Object o with solid voxels x_1..x_N, centroid c = mean x_i, voxel features phi_i. Relative density
    rho_i = 1 + f(phi_i) - mean_j f(phi_j).
The mean density is 1 for every f, so the offset of the centre of mass from the centroid is exactly
    d_o = (1/N) sum_i (x_i - c) f(phi_i),                                   (the centring term vanishes because sum_i (x_i - c) = 0)
a LINEAR functional of f. With f ~ GP(0,k):
    K(o,o') = Cov(d_o, d_o') = 1/(N N') sum_i sum_j (x_i - c)(x'_j - c')^T k(phi_i, phi'_j)   in R^{3x3}.
Training needs one 3-vector per object (a balance point), no voxel density label. Loss: sum_o |d_o - d_o^ref| + lambda |f|_k^2 (Euclidean norm, robust).
Representer form: only finitely many bounded linear functionals of f enter the loss, so the minimiser is
    f(phi) = sum_o' (1/N') sum_j a_o' . (x'_j - c') k(phi, phi'_j),   a_o' in R^3;
solved by iteratively reweighted kernel ridge regression (weights 1/max(|r_o|, eps)). Sums of kernels over feature groups; random Fourier features; 2x2x2 cells.
Proposition (symmetry). Let g be a rotation or reflection and suppose the features are carried along, phi_{g o}(g x) = phi_o(x). Then K(g o, o') = g K(o, o') and the
prediction satisfies d(g o) = g d(o). If g o = o (shape and features symmetric), d(o) lies in the fixed subspace of g; it is zero if some g has no fixed direction.
Caveat to state: our feature set contains box coordinates, so the exact equivariance holds only for the feature groups without them.
Second moments are linear in f as well: about the centroid, S_o = (1/N) sum_i (x_i-c)(x_i-c)^T (1 + f_i - mean f). They can be added as further observations.

## 2. Moment projection (code: fe.py tilt)
Given a density field p (unit mass) and a target centre m, take q* = argmin_q KL(q || p) subject to E_q[x] = m.
If m is inside the convex hull of the support, the solution is unique: q*(x) = p(x) exp(l.x)/Z, where l minimises the convex dual log sum_x p(x) exp(l.(x-m)).
Newton's method on 3 variables; Hessian = covariance of x under q. Properties used: positivity kept, support kept, no change if E_p[x] = m.
Development check: moving the track E trees to the true centre lowers inertia error .0895 -> .0728 and L1 .348 -> .330 (information about the centre also improves the field).

### 2b. Six moments (code: tiltlib.py, tilt7.py)
Same projection with six statistics: the coordinates u in the principal frame of the uniform solid and their squares. Targets: centre of mass from the integral kernel, second moments from the
same kernel with the inertia functional (the inertia about the centroid along fixed axes is linear in f as well). Solution q*(x) = p(x) exp(a.u + b.u^2)/Z, b may have either sign because the support is bounded.
A small ridge on (a,b) keeps it defined when a predicted moment lies outside the reachable set. Weights of the predictions against the field's own moments are chosen on development objects.
Development (trees s2 + PRISM trees): 2.268 / .0782 / .2972 -> 2.216 / .0762 / .3022 with weights .5 (centre) and .3 (inertia). The L1 error rises slightly: say so.

## 3. Region hints from a frozen vision-language model (ask40.py; X5, X7)
Exterior voxels are clustered into at most 6 regions; numbered colour overlays on 3 renders + 3 plain renders + the photograph; one line of JSON with material and density per region.
NOT claimed as new by itself (see RELATED_NOTES.md). What we add: the answers are treated as noisy surface hints, calibrated by learned models that predict the hidden interior.

## 4. Hint-conditioned slot network (net41.py)
Slots for parts plus one for empty space, matched to parts by the Hungarian algorithm; physical loss on centre of mass and inertia; pre-trained on PhysXNet with simulated hints
(density of the part seen at the nearest exterior point; noise, wrong parts, coarse regions, hint drop-out). One set of weights for both tracks: the hidden-surface input is switched off at random.

## Error analysis (development objects, 499)
2.56 of the mean 2.77 % offset is vertical (scan frame). Largest errors: spoons, forks, scissors, screwdrivers, hammers (metal against plastic or wood).
Image embeddings (SigLIP, ridge) predict the signed vertical offset with r = .12-.17; section profile .48; trees .66; region hints with no training .78 on the first 40 objects.

## 5. Weight (code: weigh.py, mass2.py; X8)
ln m = ln V + g(x): kernel regression with least-absolute-error loss; kernels over 28 shape descriptors, image embedding, the model's weight answers and hidden states; unpenalised offset = answer of the
vision-language model. Compared with PRISM's two-stage ridge on the same folds. Asking a model for a weight is not new (RELATED_NOTES.md); the calibrated fusion and the test on weighed objects are ours.

## Corrections
- 2026-12-25, 11:15: in ikr.py the feature group "cells" read the cache file of all 238 voxel features (same file name), so the development lines "geom+cells+d28", "S only" and "base5+S" of ikr3/ikr4 were computed
  with all voxel features instead of the free-space cell features. The check of the confirmation code path found it (block difference larger than the block). Those lines are not used; the final file of "S only" was deleted.
  The lines in use ("sum5", "base5", "geom+d28", "base5+S+hid.d28") do not contain this group and passed the check (largest block difference below 5e-4 of the block).

## Results on development objects that go into the paper as they are (2026-12-25)
- PRISM rerun: trees 2.277 / .0786 / .3008, neural 2.303 / .0787 / .3130, hybrid 2.236 / .0764 / .2987 (centre of mass % / inertia / L1).
- Network pre-trained on PhysXNet with simulated hints (9,000 steps; held-out PhysXNet 2.65 % against 4.79 % uniform): without XDen-1K training 3.461 / .1168 / .4304, worse than uniform (2.775 / .1090 / .3797);
  scaled by .3 in log density 2.613 / .1013. Its features in the kernel: 2.260 (L2) and 2.290 (L1) against 2.247 without them. No gain.
- Region answers of Qwen3-VL-8B: no gain in kernels (2.268 against 2.248), small gain in trees (e1 2.305 -> ea 2.273).

## Confirmation result, balance point and inertia (scored once, 2026-12-25 15:43; lock bab92ae5..., results/com/)
336 objects, centre of mass % / inertia / L1 / density MAE:
uniform 2.883 / .1105 / .3770 / .674; VoMP 2.982 / .1123 / .3840 / .686; PRISM rerun trees 2.290 / .0733 / .2969, neural 2.295 / .0749 / .3104, hybrid 2.243 / .0725 / .2958 / .572 (reported 2.25 / .0717 / .292 / .572);
ours S 2.233 / .0714 / .2956 / .570; ours E (outside only) 2.260 / .0828 / .3406 / .606; S mixture without projection 2.241 / .0720 / .2918; projection on PRISM's own field 2.234 / .0718 / .2994.
Tests against the rerun: S centre -.010 (p = .73), S inertia -.0010 (p = .25), E centre +.017 (p = .68), E inertia +.0103 (p = .00005, worse). No win. Wording for the paper: "no clear difference with the same inputs;
outside-only input gives the same balance-point error but a clearly larger inertia error".
Region answers of the 35B model (development): trees 2.305 with and without (p = 1.0), kernels 2.276 against 2.248 without. No gain.
Gated fusion with region evidence: 304 objects -.127 (p = .0006), 443 objects -.055 (p = .08), 499 objects -.054 (p = .04), best of 35 lines; other member sets no gain. Not used.
