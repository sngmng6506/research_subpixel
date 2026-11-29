"""Fixed two-scene Middlebury Q transfer screen. Run with the extracted trainingQ directory."""
import json
import sys
from pathlib import Path

import numpy as np
from reliability_diagnostic import SCENES, extract, policies

root = Path(sys.argv[1])
training = np.concatenate([extract(root, s)["frozen"] for s in SCENES])
assert len(training) == 12259
results = {}
for scene in ("ArtL", "Teddy"):
    rows = extract(root, scene, zero_vertical_calibration=True)["frozen"]
    offsets, alpha = policies(training, rows)
    errors = np.abs(rows[:, 1, None] + offsets[:, [3, 5, 6]] - rows[:, 0, None])
    failed = errors > 0.5
    results[scene] = {}
    for i, name in enumerate(("feature", "constant", "linear")):
        rescued = int(np.sum(failed[:, 0] & ~failed[:, i]))
        harmed = int(np.sum(~failed[:, 0] & failed[:, i]))
        assert harmed - rescued == int(failed[:, i].sum() - failed[:, 0].sum())
        results[scene][name] = dict(n=len(rows), failed=int(failed[:, i].sum()),
            mae=float(errors[:, i].mean()), rescued=rescued, harmed=harmed)
print(json.dumps(dict(training=len(training), constant_alpha=alpha, scenes=results), indent=2))
