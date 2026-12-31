# Amendment X7 (2026-12-25, before any prediction or score on the confirmation objects)

What had been seen: the balance answers (X6) of the first 84 development objects. The frozen model names the parts correctly (steel shaft, plastic handle, hammer head)
but misreads "average density with empty space included": for thin metal parts it answers with the density of air. Zero-shot correlation with the true vertical offset .29,
sign accuracy .57 (trees .83 on the same objects).

Change: the questions are reworded once. For each numbered region the model now says what the part is made of and gives the weight of that part, if cut off,
divided by the part's own outer volume, with the air around the object excluded. The photograph (X6) is added to the pictures. At most three wordings are compared on
the first 84 development objects; the chosen one is then fixed for all 835 objects. The balance question is dropped unless the reworded version helps.
The paper says that the wording was chosen on development objects.

Outcome (added 2026-12-25 after 40 development objects with the first rewording, still before any confirmation prediction): zero-shot correlation with the true vertical offset .78,
sign accuracy .93 (trees .79 and .94 on the same objects). No further wording was tried. This wording, 6 regions, 336-pixel pictures and greedy decoding are now fixed for all 835 objects.
The network may take the region densities as an additional input; in its PhysXNet pre-training this input is simulated from the density of the part visible at the surface, with noise.
