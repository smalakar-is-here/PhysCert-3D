# Amendment 1, 2026-12-24, written before any cross-validation or test score of this attempt was seen
Reason: the user allowed public datasets. Extra training data (X): products of the public Amazon Berkeley Objects (ABO) catalogue that have a
listed weight, with catalogue photos and the size of their 3D model or listing. Nothing else changes; steps 4-6 of PROTOCOL.md stay in force.
A. Excluded from X, always: every ABO-500 test product, and every product that may be a variant of one. Variant = any of: same item id or same
   3D model id; same model name or model number; near-identical title (token Jaccard >= 0.8 after removing colour words); or all three sorted
   sizes within 2% AND image-embedding cosine >= 0.9. When a check cannot be made for lack of data, the other checks decide.
B. Development scenes: X-models used as features for a development scene must be trained without that scene's fold and its variants (same rule).
C. X enters as one more feature set (log mass predicted by X-models from embeddings and size) and as extra training rows. Selection stays on the
   400 development scenes, by mean ALDE, among all candidates together. One model, one test scoring.
D. Test scenes get size from the image hull, not from the catalogue. Catalogue text (title, material, weight) of a test product is never an input.
E. The number of removed variants, and the result of the best model WITHOUT X, are reported beside the main result.
