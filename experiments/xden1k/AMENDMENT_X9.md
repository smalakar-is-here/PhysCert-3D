# Amendment X9 (2026-12-25, before any confirmation prediction and before any mass of a weighed object was looked at)

Seen so far (development objects only): the region answers of Qwen3-VL-8B correlate at .60 with the reference offset; trees and kernels gain little from them (centre of mass about 2.27 %, mixtures 2.21 %).

Addition: a larger frozen open-weight vision-language model may answer the same region question (wording of X7, same regions, same renders at 384 px) and the same weight questions (wording of X8).
1. It runs on Kaggle CPU sessions through llama.cpp. Candidates: Qwen3.6-35B-A3B and Qwen4-35B-A3B (4-bit files). Choice of the model and of the thinking mode by speed on six objects and, if both are fast enough,
   by agreement with development references only. The choice is written down here before the confirmation objects and the weighed sets are asked.
2. Answers are inputs of our learned models in the same way as those of X5-X8. The rules for the lock, the tests and the claims stay as they are.
3. The model is newer than the public weighed sets and may have seen descriptions of these products. This is stated in the paper; YCB is not used alone for a claim.
4. PRISM's own number stays the target. No PRISM rerun with these answers is needed for the test, but an ablation without vision-language answers is reported.

## Choice of the model (written 2026-12-25, 15:35, before any confirmation object or weighed object was asked)
Trial on three region and three weight questions (Kaggle CPU, 4-bit files): Qwen3.6 without thinking 214-223 s and 139-148 s per question; Qwen3.6 with thinking gave no answer within 2,500 tokens (six of six empty);
Qwen4 without thinking 248-289 s and 159-200 s; Qwen4 with light thinking 505-553 s and 195-302 s.
All 499 development objects were then asked with Qwen3.6-35B-A3B without thinking:
- regions: zero-shot correlation with the true vertical offset .611 (8B: about .60). Used in trees and kernels they do not lower any error (exterior trees 2.305 with and without, p = 1.0; kernels 2.276 against 2.248).
  The region question is therefore NOT asked for the confirmation objects, and the balance-point model contains no answer of a vision-language model.
- weight: correlation of the log bulk density with the reference .699 (8B: .502).
**Chosen: Qwen3.6-35B-A3B without thinking for the weight question.** The rules for a second model and for the wordings are in AMENDMENT_X10.md.
