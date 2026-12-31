# Best published ABO-500 test values per metric (collected 2026-12-24, before any score of this attempt)
| Metric | Value | Method | Source |
|---|---|---|---|
| ADE (kg), lower | 7.530 | Physically Guided Visual Mass Estimation, self-attention (IJCAI-26) | arXiv 2601.20303, Table 2 |
| ALDE, lower | 0.631 | VoMP (ICLR'26) | tuples in our Table 7 |
| APE, lower | 0.767 | PUGS (ICRA'25) | tuples in our Table 7 |
| MnRE, higher | 0.600 | Gen2Physics (arXiv'26) | tuples in our Table 7 |
The IJCAI-26 paper trains regression models; it does not state its ABO training data or split. It is not cited in v3.5 and should be.
Protocol step 6 wrote that published methods do not train on ABO weights as far as we know; that is uncertain for this paper.
