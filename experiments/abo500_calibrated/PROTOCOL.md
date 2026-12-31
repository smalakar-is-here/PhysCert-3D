# ABO-500 calibrated mass: protocol, fixed 2026-12-24 before any feature, model or score of this attempt existed

STATUS: POST HOC. The 100 test scenes were scored once on 2026-12-23 with the uncalibrated pipeline (APE 6.04). From that run we know
that the solid-interior assumption overestimates mass, and that predictions rank objects well (0.84). That knowledge motivates this attempt.
No test label is read again until step 5.

1. Data: official split. Development = train (300) + val (100). Inputs = RGBA images and cameras only. The archive's captions, material and
   thickness hints, depth, point clouds and patch features are not used. Labels are read for development scenes only.
2. Features: (G) geometry of the VH-v4 hull, 64^3, silhouette box, as before; (E) image embeddings of frozen public encoders on 6 views chosen by
   farthest-point sampling; (Q) answers of a frozen public vision-language model to fixed prompts, with measured size given in the prompt.
3. Candidates: power law in hull volume; ridge, random forest, gradient boosting and Gaussian process on G, G+E, G+Q, G+E+Q; and the plain mean
   of the log predictions of the best model of each feature set. Target = log mass. Hyperparameters are chosen inside the development folds.
4. Selection: lowest mean ALDE over 10 repeats of 5-fold cross-validation on the 400 development scenes. Near-duplicate products stay in one fold.
   ONE model is selected and used for all four metrics. No metric-specific versions.
5. Test: the selected model is refitted on all 400 scenes. Its 100 test predictions are written and hashed, then scored ONCE with the metric code
   used before (clip 0.01-100 kg; ADE, ALDE, APE, MnRE; 10,000 bootstrap resamples). No change afterwards. Reported whichever way it goes.
6. Claim rule, per metric: "better than the best published value" only if the point estimate is better; "clearly better" only if the 95% interval
   excludes that value. Published methods do not train on ABO weights as far as we know; ours does. Every claim must say "supervised".
   The result is also given without test scenes that have a near-duplicate in development.
