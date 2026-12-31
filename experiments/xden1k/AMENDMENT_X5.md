# Amendment X5 (2026-12-25, before any prediction or score on the confirmation objects)

What had been seen: the development results listed in X4, plus the loss curve of the first pre-training run. Nothing from this amendment had been run.

Change: a frozen vision-language model (Qwen3-VL-8B-Instruct, public weights, 4-bit) may supply input features in both tracks.
1. It sees only the exterior renders of an object, the same pictures with numbered coloured regions, and the metric size. The regions are clusters of
   exterior voxels made from the lifted image features and positions. No label, part name, part file, category, photograph caption or X-ray is shown to it.
2. One fixed prompt and greedy decoding for all 835 objects. It is not trained or tuned on XDen-1K.
3. Its answers (density of each region including hidden content, hollowness, a short description) and its hidden states at those answers become features.
   Any reduction of these features (PCA) is fitted on development objects only.
4. They are kept in the final model only if three-fold development results improve on both primary metrics together (mean of the two relative changes);
   the ablation is reported either way.
5. The paper states that this is outside knowledge that PRISM did not use, like the PhysXNet pre-training of X2.
