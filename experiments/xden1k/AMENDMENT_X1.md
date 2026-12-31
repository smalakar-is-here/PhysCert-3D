# Amendment X1 (2026-12-25, before any prediction or score on XDen-1K)

PRISM's image encoder DINOv3 ViT-L/16 is distributed under manual gating (licence acceptance and approval by the provider).
We do not use it. DINOv2 ViT-L/14 (`facebook/dinov2-large`, Apache-2.0, 448 px, 32 x 32 patches, 1024 channels) replaces it
in **both** our model and the PRISM rerun, so both systems see the same image features.
Consequences:
- The PRISM rerun is "PRISM code with DINOv2 features", not an exact reproduction, and is named so wherever it is shown.
- Under rule 3 of the protocol, PRISM's reported numbers (2.25 % and .072) stay the target if the rerun is worse.
- Everything else in PRISM (split, registration, metrics, SigLIP, descriptors, model settings) is unchanged.
