# Mass of scanned objects: locked test, scored once (2026-12-25, 20:06)

Rules: Amendments X8 and X10. Lock: LOCK.json (sha256 ac777697..., 19:43, before any weighed or confirmation mass was read). Readings g3_0, g3_2, s3_0 of Qwen3.6-35B-A3B; best five of 16 candidates.

| Set | Objects | Reported by PRISM (ALDE) | PRISM rerun | Ours | Without the VLM | Difference to rerun, 95% interval | p | Holm p | Win under the rule |
|---|---|---|---|---|---|---|---|---|---|
| XDen-1K (mass from X-ray density) | 835 | .38 | .384 | **.345** | .363 | -.039 [-.055, -.024] | 5e-6 | 1.5e-5 | **yes** |
| ALLSIDES (weighed) | 181 | .50 | .498 | .477 | .472 | -.021 [-.062, +.019] | .31 | .31 | no |
| YCB (weighed) | 48 | .50 | .497 | .396 | .437 | -.101 [-.192, -.010] | .037 | .073 | no |

After the score, nothing refitted (after_mass.log): on the 336 XDen-1K objects that were never used for a choice, .340 against .385 (p = .0005); on the 499 development objects .349 against .384.
Pooled weighed objects (not planned, not a claim): .460 against .498, p = .05.

**What may be claimed:** the lowest error we know of for mass on XDen-1K. **What may not be claimed:** an improvement on weighed objects; the means are lower on both sets, but the planned test does not confirm it.
The XDen-1K reference mass is an integral over a reconstructed density, not a scale reading. The vision-language model may know YCB objects.
These three sets are used up: no second scoring with a changed model.

Rehearsal with synthetic masses (mass_dry.log): no set gives a win (Holm p .64 to .79).
