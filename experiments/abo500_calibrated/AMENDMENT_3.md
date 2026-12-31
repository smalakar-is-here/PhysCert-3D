# Amendment 3, 2026-12-24, written before any cross-validation or test score of this attempt was seen
NEW CANDIDATE: DimMix, a network with a dimensional mixture of mass laws.
Idea. Silhouettes bound the outer shape but not the interior (Theorem 1), so "volume x density" is the wrong law for most products. Real objects
follow one of three laws, each with its own power of scale: solid m = rho V (s^3), shell or board m = sigma A (s^2), frame or wire m = lambda E (s^1).
Model. From image embeddings and scale-free hull shape, the network predicts law weights pi (softmax) and three bounded coefficients:
rho in [5, 9000] kg/m3, sigma in [0.02, 300] kg/m2, lambda in [0.005, 100] kg/m; mass = pi1 rho V + pi2 sigma A + pi3 lambda E, with V, A, E = volume,
area and summed side lengths of the hull measured from images. Absolute size reaches the coefficients only through one small branch.
Training. (1) catalogue photos, with the measures of the listed box; (2) renders R through the same hull code, plus the development training fold.
Loss: mean absolute log error. Six views are averaged after encoding; during training, random subsets of views are used. Five seeds are averaged.
ABLATIONS, all with the same encoder, data, seeds and training length: (a) plain head: same inputs, direct log mass; (b) solid law only;
(c) DimMix without the size branch (exactly scale-covariant within each law); (d) DimMix without renders R; (e) DimMix without photos.
NOVELTY CLAIM RULE. The architecture is claimed as helpful only if DimMix has lower development ALDE than (a) and (b), one-sided Wilcoxon over the 400
scenes, Holm p < 0.05. If it is only equal, the paper says so and may still use the law weights for interpretation, not for accuracy.
DimMix, (a), and the plain mean of the log predictions of DimMix and the best model of model_select2.py join the candidates. Selection stays: lowest mean
ALDE on the 400 development scenes. Because networks are slow, DimMix and its ablations use 3 repeats of 5 folds instead of 10; the final
comparison between candidates uses the same 3 repeats for all. Test rules are unchanged.
