# Amendment 4, 2026-12-24, written before any cross-validation or test score of this attempt was seen
A. BATCHED ANSWERS. vlm.py is replaced by vlm_batch.py: same model, prompts and greedy decoding, 16 scenes per pass for the first batch and 28 after that, instead of one, because the server
account is limited to half a CPU core (77 s per scene unbatched). The two or three unbatched answers already written are not used.
Note, 2026-12-24: 80 scenes were also answered on Kaggle T4 cards, but the H200 went on to answer all 500 scenes itself (16 in a batch of 16, 484 in batches of 28).
Only the H200 answers are used.
B. TUNED ENCODER, feature set T. SigLIP so400m (patch 14, 224 px) with its last 12 blocks trained, and the DimMix head of Amendment 3, trained to predict log mass.
Stage A: catalogue photos with the measures of the listed box, 8 epochs. Stage B: photos plus the renders R with measures from the hull code, 6 epochs.
NO benchmark scene, development or test, is used in either stage, so one tuned encoder serves all folds. Products excluded by Amendment 1 stay excluded;
stage A also drops every product whose size is within 2% of a benchmark product, which is stricter than the image check of Amendment 1.
Training length is fixed in advance. Five percent of catalogue products (split by brand and model name) are held out only to report the catalogue error.
Output per scene: mean over the six views of the predicted log mass, and the three mean law weights. These four numbers form T.
Seeds 0, 1, 2 are averaged; if fewer finish, the number used is reported.
C. CANDIDATES. model_select2.py gains the flag T, handled like X: feature sets with +T and with all of the enabled flags together. T is supervised by catalogue weights and is
disclosed as such, and the best model without X and T is also reported. Selection rule, test rules and targets are unchanged.
