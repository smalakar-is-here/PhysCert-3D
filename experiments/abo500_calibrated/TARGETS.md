# Best published ABO-500 test values per metric, version 2 (2026-12-24 15:00, before any cross-validation or test score of this attempt was seen)
Version 1 (TARGETS_v1_superseded.md) missed papers from June to September 2026. The new bar is higher.
| Metric | Value | Method | Source |
|---|---|---|---|
| ADE (kg), lower | 4.73 | PhysVGGT (single image, trained on ABO catalogue weights) | arXiv 2609.18920, Tables 1 and 13 |
| ALDE, lower | 0.457 | AdaVoMP, Ours-H | arXiv 2606.18231, Table 3 |
| APE, lower | 0.512 | AdaVoMP, Ours-H (named ARE; assumed equal to APE, to be checked in its Appendix D) | arXiv 2606.18231, Table 3 |
| MnRE, higher | 0.667 | AdaVoMP, Ours-H | arXiv 2606.18231, Table 3 |
Others: PhysVGGT ALDE 0.574, APE 0.787, MnRE 0.655; AURA 8.33/0.582/-/0.634; GaussianProperty ADE 5.96; Pixie 8.231/0.654/0.875/0.584; SiPhy 7.78/0.74/1.00/0.58.
Caution: baseline values differ between papers (VoMP ADE 8.433 published, 37.372 reproduced in arXiv 2608.07726), so comparisons across papers are not exact.
PhysVGGT holds the 100 test objects out of training; it does not say whether variants of them were removed. We remove variants.
