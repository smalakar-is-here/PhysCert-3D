# Amendment X2 (2026-12-25, before any prediction or score on XDen-1K)

Outside data and outside weights that our model may use. None contains XDen-1K objects or labels.
- **PhysXNet** (`Caoza/PhysX-3D`, file `PhysXNet.zip`, GPL-3.0): PartNet objects with one annotated density per part.
  The densities were annotated with a language model and people, not measured. Used for pre-training only.
- **VoMP 1.1** (`nvidia/PhysicalAI-Simulation-VoMP-Model`, NVIDIA Open Model License): a released network that predicts a density per voxel.
  Used frozen, on the same ten renders. Its field is (a) an input to our model and (b) a zero-shot baseline that is reported whatever it scores.

Consequences
- PRISM uses no such data. A comparison with PRISM is therefore a comparison of systems, and the text must say that ours uses extra data.
- An ablation without PhysXNet and without VoMP is run on the development folds and reported.
- Every choice about how to use them is made on the development folds. The confirmation rules of the protocol are unchanged.
