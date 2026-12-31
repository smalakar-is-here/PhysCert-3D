# Amendment 2, 2026-12-24, written before any cross-validation or test score of this attempt was seen
Reason: the user allowed synthetic data. Extra training data (R): renders of public ABO 3D models (CC BY 4.0) of products in catalog500.pkl, i.e.
without the 500 benchmark products and their variants. Cameras: the 30 directions and intrinsics shared by all ABO-500 scenes (read from a
training scene), radius scaled to the model. Each model goes through the same mask, box and visual-hull code and the same six views as a benchmark scene.
The true size or volume of a rendered model is NOT a feature; only what its images give. Its listed weight is the target.
R rows are added to the training part of every fold and to the final refit. They never enter a validation fold, so scores stay on benchmark scenes.
Quality check without weights: development products are rendered the same way and compared with their benchmark images and hulls.
New candidates: every model of model_select2.py trained with R rows. Selection and test rules are unchanged.
