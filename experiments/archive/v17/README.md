# v17 reproduction archive (v18.0, 2026-12-03)

This directory preserves the original seven independent numerical/software diagnostic scripts and their JSON outputs, not a new localization model, physical experiment, or reproduction of the original LIIF-S paper. The authoritative assumptions, interpretations, and limits remain in the linked research notes.

| Script and matching JSON stem | Research record | Original counted checks |
| --- | --- | ---: |
| grid_consistency_v172 | [GRID-1](../../../research/GRID_CONSISTENCY_V172.md) | 401 |
| grid_distill_v173 | [GRID-2](../../../research/GRID_DISTILLATION_V173.md) | 802 |
| fusion_v174 | [FUSION-1](../../../research/POSTERIOR_FUSION_V174.md) | 801 |
| intrapixel_v175 | [PIXEL-1/2](../../../research/INTRAPIXEL_RESPONSE_V175.md) | 1333 |
| blur_calibration_v176 | [PIXEL-3/4](../../../research/BLUR_CALIBRATION_V176.md) | 2149 |
| sliif_semantics_v178 | [registration audit](../../../research/LIIFS_REPRODUCIBILITY_V178.md) | 24 |
| sliif_coordinate_gradient_v179 | [gradient audit](../../../research/COORDINATE_GRADIENT_V179.md) | 410 |

## Integrity and replay

On 2026-12-03 all fourteen original local files matched their historical SHA-256 in the research notes. Their exact text was transferred without rewriting the code/results; Git blob IDs checked against the original local bytes before commit and all fourteen verified by reading the committed files at 7c02dbde7c61d319c61d33e589976b5dd859b092. All seven original Python scripts were independently rerun in a fresh directory, and their generated JSON files matched archived originals byte-for-byte. Local environment: Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.10.0+cpu; OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1. This is same-environment replay, not cross-platform or independent scientific validation.

From this directory, in a shell with those dependencies installed:

```sh
set -e
original="$PWD"
scratch=$(mktemp -d)
cp ./*.py "$scratch/"
(
  cd "$scratch"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  for f in ./*.py; do
    python "$f"
    cmp "${f%.py}.json" "$original/${f%.py}.json"
  done
)
echo "Seven exact JSON replays passed; scratch: $scratch"
```

Never execute the archived scripts directly in this directory: most write their adjacent result file, and fusion uses exclusive creation. Different dependency versions/platforms may produce small numerical differences; investigate rather than replacing frozen outputs. No package lock or cross-platform replay has been validated. Original files contain no external image inputs or pretrained weights. v176 initial unsuccessful solver-tolerance run and v174 original count-metadata version are historical local artifacts, not included here; retain their research-note disclosures. Earlier v16.x and other unarchived experiments are outside this scope. v17.7 was a literature audit, not an executed experiment.

## SHA-256 of archived originals

```text
67ef81c4c96133c6029bfbace51b3e0cbb802a1acab688f74a95e7accb6d5c58  grid_consistency_v172.py
ea9039cbe051b95375285d3996440af13499a7bc3bd3db60a3802f028d999fe4  grid_consistency_v172.json
7a84c0200fd18e09e00eb5245eb48b955c15f2de6950a81fb47b583c08b1e460  grid_distill_v173.py
25efeb775273f59f1a870280ad36e53d5a24587f14b97ed53453deca1f66698d  grid_distill_v173.json
037ba910dcd922771c752e5075e5e1746365cb4e1ea91deba9d6caeeadbfca9f  fusion_v174.py
71c5b13100deb0509951eb6751651a4d34e7948069de5eb1a9050e970772422a  fusion_v174.json
15ae9a98a907cdf9c2f61dd1782c42ea025a625f82367a59087c8b1c4654dd1e  intrapixel_v175.py
89595389984115b389a18420769552bd2962b59b0d2073f62a3721edb1003f41  intrapixel_v175.json
5b01b2410c8335c2697ae4c9658597ee5954f01e2c58e9247fffccf40c538840  blur_calibration_v176.py
ee6b4df216d35ef3e938e022eada8dd468e2402e4b8b199505cced65e113746a  blur_calibration_v176.json
2f5c7955e9b70d9da1e860fe9085813d1d192d5467c01b6a74d899a961bd918d  sliif_semantics_v178.py
527b2c6c0aff844b2008232ba02486b70ad92ebb147588112f73d610ab199e4c  sliif_semantics_v178.json
957284d6c67a45964a6dd7899ed782a9163727606ca86129949937a6e086ef44  sliif_coordinate_gradient_v179.py
106b978acf935e1ea3decc457cfdaa8ecb5605c9306899bd4d1e50ceab3eaccb  sliif_coordinate_gradient_v179.json
```

Physical-validation gate and LIIF-S reproduction blocker are unchanged. No new image performance or AI novelty claim.
