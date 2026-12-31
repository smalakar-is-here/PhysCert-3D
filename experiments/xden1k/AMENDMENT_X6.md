# Amendment X6 (2026-12-25, before any prediction or score on the confirmation objects)

What had been seen: everything in X4 and X5, plus (development objects only) the track S trees 2.300 / .0793 / .299 and an error analysis:
2.56 of the mean 2.77 % offset lies along the vertical axis of the scan frame, and the sign of the vertical offset (upper or lower half denser)
is right for 78 % of the total offset in the track E trees. No answer of the vision-language model had been seen.

Changes
1. The frozen model of X5 is also asked where the object balances along its vertical axis. It sees the dataset's outside photograph of the object and two upright
   renders with a height scale from 0 to 100, and is told the height of the centre of volume, which follows from the mesh. The photograph is an exterior input that
   PRISM also uses (for mass). The answers, the log-odds of "upper half denser" (mean over both answer orders) and hidden states become object-level features.
2. The predicted density field may be corrected so that its first (and second) moments match an object-level prediction: the correction is the smallest change in the
   Kullback-Leibler sense, q'(x) proportional to q(x) exp(a.x + x'Bx). The object-level predictor and its strength are fitted on development objects,
   inside the training folds, and are fixed before the lock.
3. X5 item 4 applies: both additions are kept only if development results improve, and the ablation is reported either way.
