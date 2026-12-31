# Amendment X10 (2026-12-25, before any weighed object or confirmation object was asked for its weight, and before any weighed mass was looked at)

Seen so far (XDen-1K development objects only): nested three-fold ALDE of our kernel model .374 to .386 with one weight answer against .409 to .414 for PRISM's two-stage model on the same objects; .369 with
two wordings of the 8B model and one of the 35B model together (p = .0003). Averages over wordings correlate better with the reference than single answers (.502 and .553 -> .621; with the 35B model .741).

1. **Wordings.** The 35B model gets the two wordings of X8 with the two view sets (runs 0 to 3). It is also served on the H200 from a 3-bit file, about 40 times faster than on the Kaggle CPUs.
   Which file and which runs are used is decided by the nested ALDE on development objects.
2. **Second model.** The answers of Qwen4-35B-A3B with light thinking (run 0; development objects being asked now) are added if they lower the nested ALDE on development objects. Same for the runs of the 8B model.
3. **Candidates and nested choice.** The kernel model is not one fixed configuration but a short list of candidates (feature groups x offset on the answer x training on all data sets or on the target set only).
   For every outer fold the candidates are ranked by their inner five-fold error on the target set's training objects, and the predictions of the best three are averaged. The list is fixed in the lock file. Nothing of a held-out fold is used.
   On development objects the average of the best three was better than the best one in every comparison that contained weight answers.
4. **Word features.** Indicators of material and content words in the text answers, from word lists written before any answer on a weighed object existed (mass2.py, WORDS).
5. **Ablation in the lock file:** the same procedure without any vision-language answer, and the untrained answers alone.
6. Tests, data sets, folds and the condition for a win stay as in X8. The mass of the XDen-1K confirmation objects is opened only after the lock of the balance-point part (done: LOCK bab92ae5...).

## Outcome of rules 1 and 2, first part (written 2026-12-25, 16:02, before any weighed or confirmation object was asked)
The 3-bit file (UD-IQ3_S, H200) and the 4-bit file (UD-Q4_K_M, Kaggle) have the same quality on 499 development objects (run 0: correlation .699 and .699, error after one factor .527 and .529).
**The weighed objects and the XDen-1K confirmation objects are therefore asked with the 3-bit file on the H200, runs 0, 2, 1, 3 in this order.** Which of these runs enter the kernel model is decided on development objects before the lock.

## Addition (2026-12-25, 16:25, before any answer on a weighed or confirmation object existed)
The 4-bit file of the same model also answers run 0 for the weighed and confirmation objects (uiu CPU and Kaggle CPU), because on development objects the average of both files correlates better with the reference
(.722 against .699) and the nested error with both is .369 against .376 with the 3-bit file alone. Whether these answers enter the final model is decided on development objects before the lock.
(16:45: the uiu part was stopped before its first answer because another job uses that machine; the 4-bit answers come from Kaggle only.)

## Outcome of rule 1, second part (2026-12-25, 17:36; development objects only; no weighed mass and no confirmation mass opened)
Nested three-fold ALDE on 499 development objects, mean of the best three candidates (PRISM's two-stage model .409): runs 0 and 2 of the 3-bit file .366; all four runs .372; runs 0 and 2 plus run 0 of the 4-bit file .361.
Runs 1 and 3 do not help and are not asked for the other objects. The mean of the best five gives .365 and .360, of all eight .366 and .360, so three to eight are equivalent; the lock uses the best five (the number is part of the lock file).
Still open, to be decided on development objects before the lock: whether the 4-bit run (Kaggle) or the two runs of the 8B model are added.

## Outcome of rule 2 and one more run (2026-12-25, 17:55; development objects only; no weighed mass and no confirmation mass opened)
Nested ALDE with the mean of the best five candidates: runs 0 and 2 of the 3-bit file .365; plus the 8B runs .367; plus the 4-bit run .360; plus both .360. The 8B answers are therefore not used.
The 4-bit run asks the same question as run 0, so its gain comes from averaging a second reading. The same can be had faster: run 0 is asked a second time on the H200 with sampling (temperature 0.7, seed 1; tag s3),
first for the development objects, then for the weighed and confirmation objects. Rule: the lock uses runs 0, 2 and s3 if their nested ALDE (best five) is at most .362; otherwise runs 0, 2 and the 4-bit run, once Kaggle has
answered all objects. Qwen4 is not used in this lock (its development answers are not complete).

## Outcome of the last rule (2026-12-25, 19:12; development objects only; no weighed mass and no confirmation mass opened)
Runs 0 and 2 plus the sampled second reading of run 0 (s3): nested ALDE .369 / .360 / .359 / .362 for the best one / three / five / eight candidates (PRISM's two-stage model .409, difference for the best five -.0497, p = .00005).
.359 is at most .362, so **the lock uses runs 0, 2 and s3, best five candidates (spec_mass_s.json)**. In 37 of the 499 sampled answers a field is missing; they are used as they are (the parser and the features treat missing fields as before).
The 4-bit answers of the weighed and confirmation objects are not used in this lock.
Code: the linear solver in mass2.py (`fit`) now uses a Cholesky factorization instead of an explicit inverse, about seven times faster. On test problems both versions agree to 1.1e-13. The lock file contains the hash of the new code.
