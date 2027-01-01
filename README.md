<div align="center">

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/smalakar-is-here/smalakar-is-here/main/assets/repo-PhysCert-3D-dark.svg"><img alt="PhysCert-3D: Auditing mass properties estimated from multi-view 3D reconstruction" src="https://raw.githubusercontent.com/smalakar-is-here/smalakar-is-here/main/assets/repo-PhysCert-3D-light.svg" width="100%"></picture>

[Research profile](https://github.com/smalakar-is-here) &emsp; [Website](https://smalakar-is-here.github.io/)

</div>

# PhysCert-3D

Code and results for the paper **PhysCert-3D: Auditing Center-of-Mass and Inertia Estimates from Multi-View 3D Reconstruction** by Swagotam Malakar and Md. Suzauddola, Department of Computer Science and Engineering, United International University, Dhaka, Bangladesh.

The paper asks how far images alone can certify the mass properties of a reconstructed mesh. It reconstructs 45 CAD objects with four methods (539 meshes), certifies each mesh by conformal risk control (`CRC-PhysRoute`), and introduces `DimMix`, a mixture of a solid, a shell and a frame mass law.

| At a glance | |
|:--|:--|
| **Question** | How far can images alone certify the mass properties of a reconstructed mesh? |
| **Evidence** | 539 meshes of 45 CAD objects, from four reconstruction methods |
| **Check it** | `python scripts/check_paper_numbers.py` |
| **Status** | Manuscript prepared for submission |

## Check the numbers

This recomputes the main numbers of the paper from the tables in `results/`. It needs only numpy and pandas and takes a few seconds.

```bash
python scripts/check_paper_numbers.py
```

## Run the tests

```bash
pip install -r requirements.txt
PYTHONPATH=src pytest tests
```

All 36 tests pass on Python 3.12 without a GPU, in about one minute. The GPU packages for the reconstructions (torch, gsplat, SAM 2, DUSt3R/MASt3R) are listed as comments in `requirements.txt`.

## Contents

| Folder | Contents |
|---|---|
| `src/physcert3d/` | Library: CAD object generator and renderer, reconstruction runners, mesh closure, certifier, mass properties, statistics |
| `scripts/` | Sweep, ablations, first versions of the figures and tables, and the number check |
| `tools/` | Job workers and scoring after the sweep |
| `experiments/` | One folder per later experiment, with its rules and recorded hashes |
| `figures/` | Plotting code of the ABO-500 and weighed-object figures |
| `results/` | Result tables behind the paper |
| `data/fydp20/` | Audit tables of the 20 real captures (Track A) |

| Paper | Code | Results |
|---|---|---|
| Track B, image-only inputs (Section 5.3) | `src/`, `experiments/observable_features/` | `results/final_specific_inertia/spec/final/obs/` |
| Track B, CAD box and features | `src/` | `.../final/truebox/` |
| Track B, image box and CAD features | `experiments/observable_features/` | `.../final/cadref/` |
| Stronger scores, mask and pose noise | `experiments/robustness_v34/` | `results/robustness_v34/` |
| Table plane and side views | `experiments/table_plane/`, `experiments/side_view/` | `results/table_plane/`, `results/side_view/` |
| Vision-language densities (Mode B1) | `experiments/mode_b1/` | `results/mode_b1/` |
| ABO-500, volume times density | `experiments/abo500/` | `results/abo500/` |
| ABO-500, DimMix | `experiments/abo500_calibrated/` | `results/abo500_sota/` |
| XDen-1K, ALLSIDES, YCB | `experiments/xden1k/` | `experiments/xden1k/results/` |
| image2mass household objects | `experiments/image2mass/` | `experiments/image2mass/locked/` |

`src/` is the version used for the final runs. The inertia distance in the paper uses unit-mass inertia; columns that end in `_raw` hold the distance of full tensors, as the sweep first computed it.

## Recorded hashes

Rules, scoring code and locked predictions were hashed during the project (`*.sha256`, `SHA256SUMS*`). What to know when checking them:

- The files `test_locked.csv` (ABO-500), `LOCK.json`, `pred.npz` and `RESULT.json` (image2mass) and the XDen-1K result files match their recorded hashes.
- `results/final_specific_inertia/SHA256SUMS.txt` covers the tables of the 539 reconstructions. It was made for this release on 2026-12-31, so it lets you check your copy but is not a record from before the analysis.
- Some lists hold several hashes of one file, because each amendment was hashed again. The last entry is the current one.
- `experiments/abo500_calibrated/prereg_sota.sha256` was written before Amendments 5 and 6. Five listed files were edited after that and were not hashed again: `AMENDMENT_4.md`, `dimmix.py`, `final_test.py`, `tune.py` and `xmodel.py`. The list therefore does not cover their final versions. The test predictions were hashed before the test weights were read, and that hash matches.
- Paths in the lists are those of the original machines. Some listed files are not in this repository (see below).

## Not included

- Meshes, renders and image embeddings, because of their size.
- Third-party data: ABO and ABO-500, XDen-1K, ALLSIDES, YCB and image2mass. Please get them from their owners.
- Scripts that only started jobs on our own servers or Kaggle accounts. Account names inside result tables were replaced by `kaggle_account_1` and `kaggle_account_2`; nothing else in those tables was changed.

Many scripts in `experiments/` contain paths of the machines they ran on and will need new paths elsewhere.

## Use of generative AI

Claude (Anthropic) wrote and ran much of the experiment, analysis and plotting code. The paper describes this in its Acknowledgments.
