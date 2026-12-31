# Amendment 6, 2026-12-24, before any test score. One opening of the test weights, all numbers at once
PRIMARY: the model selected by compare.py (lowest mean ALDE on the 400 development scenes, 3 repeats), after all available tuned encoders are averaged. Only it carries a claim.
SECONDARY, locked and scored together with it, for the tables only:
 dimmix (if not primary), plain (plain head), dimmix_s90 (trained without look-alikes >= .90 of any size), tuned_only (tuned encoder alone, no benchmark label),
 gb_GE (gradient boosting on G+E: best model without catalogue data) and gb_GEX.
Every row: ADE, ALDE, APE, MnRE with 95% bootstrap intervals, on all 100 scenes and on the scenes without a near duplicate in the development set. Predictions clipped to 0.01-100 kg.
A target counts as "better" if the point value is better and "clearly better" if the whole interval is. No scene is removed. If a label looks wrong, the number without it may be given in the text,
marked as post hoc. The result is reported whichever way it goes. No model is changed after this.
