# T9m — Stage A pipeline integration (v4.8, 2026-12-01)

EMPIRICAL SOFTWARE CHECK ONLY. No actual DIC data, acquisition, algorithm change or accuracy claim. Stage B comparators not part of this run.

## Provenance
Direct git remote DNS failed; retrieved exact sources via connected GitHub and reconstructed local files; all Git blob SHA values matched:
- dic_budget.py e08e21786906defa9619dbe6f95351beacc1356c
- dic_preflight.py d0b12cfffb0b5e4db70a1b586f4addec2b0764ab
- dic_transfer.mjs 7c141932fd05ddbd52048420e543698fdb597fda
- dic_decision.mjs ff8544bd292f129dd71c6d9164c3172eba9e4982
Node v22.16.0, NumPy 2.3.5, SciPy 1.17.0; BLAS/OMP threads=1. Python and both Node CLI self-tests executed successfully (transfer 7, decision 9 assertions).

## Reproduction fixture
Run from a fresh working directory with the four scripts above. Generate the following deterministic raw fixture:
```python
from pathlib import Path
import numpy as np
from dic_budget import EXPOSURES, AVERAGES
root=Path('raw'); bank=root/'bank'; bank.mkdir(parents=True)
y,x=np.ogrid[:1200,:1600]
for i,d in enumerate(np.linspace(0,1.1,46)):
    z=.5+.17*np.sin(.31*(x-d)+.19*y)+.13*np.cos(.81*(x-d)-.12*y)+.07*np.sin(.52*(x-d)+.33*y)
    np.rint(255*z).astype('uint8').tofile(bank/f'frame{i}.bin')
for e in EXPOSURES:
    for a in AVERAGES:
        folder=root/e/a; folder.mkdir(parents=True)
        for p in bank.glob('*.bin'):
            (folder/p.name).hardlink_to(p)
        np.savetxt(folder/'labels.um',np.linspace(0,1.1,46)[1:]*8.23)
        np.savetxt(folder/'labels.px',np.linspace(0,1.1,46)[1:])
```
46 unique generated frames reused via hardlinks across 12 conditions; 552 image entries and 24 label files, 576 manifested files. No independent exposures or noise conditions; source/target images intentionally identical across conditions, only for exercising interfaces. Never interpret transfer accuracy on this fixture as generalization.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python dic_preflight.py --root raw --output preflight.json
python dic_budget.py --root raw --output budget.json
node dic_transfer.mjs budget.json transfer.json
node dic_decision.mjs transfer.json decision.json
```
Run sequentially only on successful exit; actual CLI run completed. Verified preflight pass in all 12 conditions, 46 estimate rows per condition, 36 transfer rows, 15 comparisons, 90 comparison-budget cells, each paired count sums to 12. Verified Stage A source SHA256 and final input SHA256 against actual file bytes. Negative tests: mutate target_labels in transfer row from 1 to 2 -> decision CLI nonzero, no output; repeat decision with existing output -> nonzero and output hash unchanged; temporarily rename raw/1000/x1/frame1.bin -> preflight exit 2 and failure report retained, then restore. These do not establish an automated preflight-to-Stage-A gate; operator must enforce sequential execution. Additional isolate-only test used nonidentical synthetic displacement arrays with varying harmonic perturbation and validated transfer-to-decision JSON compatibility and corrupted label rejection.

## Recorded SHA256 (local outputs; not committed)
- preflight.json a498e114c518d17498b28fb8246080cbc58414f149f1528cabe92ba461a9d511
- budget.json 813f58cf8c0a14b4e5bebd3762c145f0a60fc0497bd4a406e90118d95c1ed503
- transfer.json a97195ef59c1e53f394eda002afcf21285e0aae480e76b037158f677c98404c1
- decision.json f365ff5d68e60490137b9bbb219965b3da16c65a02330b29be4fedd4e5dc28dd

## Decision
Stage A software chain verified for this synthetic fixture, not robust to every input or physically certified. Frozen sentinel issue remains; preflight is limited, and physical label mapping/reference uncertainty require human audit. No Stage B integration, measured DIC performance, independent setup transfer or AI necessity established. Next scientific step remains actual DIC archive; avoid additional theoretical variants and architectures until frozen evaluation.
