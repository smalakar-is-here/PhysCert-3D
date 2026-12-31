# Amendment X3 (2026-12-25, before any prediction or score on XDen-1K)

Our model (track E) and the VoMP baseline read 40 exterior views per object: Hammersley directions on the full sphere, 40 degree field of view,
518 px, black background, the released VoMP camera rule. Reason: VoMP averages features over views from all sides, and PRISM's ten views never see
the underside. This replaces "the same ten renders" in amendment X2. The PRISM rerun keeps its own ten views.
The renders show the outer surface only. No label, X-ray image or attenuation volume is read.
