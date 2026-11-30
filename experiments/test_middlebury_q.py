"""Synthetic file/ZIP integration test, NOT a real Middlebury evaluation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
import numpy as np
from PIL import Image
from run_middlebury_q import ARCHIVES, HERE


def run(root):
    cache = root / "archives"
    cache.mkdir()
    for name, d in [("Adirondack", 3.3), ("Piano", 2.7)]:
        p = root / "source" / "MiddEval3" / "trainingQ" / name
        p.mkdir(parents=True)
        h, w = 24, 56
        y, x = np.mgrid[:h, :w]
        def tex(x, y):
            return .5 + .23*np.sin(.47*x+.15*y) + .12*np.cos(.92*x-.7*y) + .06*np.sin(.17*x*y)
        for file, arr in [("im0.png", tex(x,y)), ("im1.png", .85*tex(x+d,y)+.08)]:
            Image.fromarray(np.round(255*arr).astype("uint8")).convert("RGB").save(p/file)
        mask = np.full((h,w),255,np.uint8)
        mask[:,:4] = 0
        Image.fromarray(mask).save(p/"mask0nocc.png")
        disp = np.full((h,w),d,np.float32)
        disp[5,10] = np.inf
        vert = np.zeros((h,w),np.float32)
        vert[:,20:24] = .1
        for file, arr in [("disp0GT.pfm",disp), ("disp0GTy.pfm",vert)]:
            with (p/file).open("wb") as f:
                f.write(f"Pf\n{w} {h}\n-1.0\n".encode())
                f.write(arr[::-1].astype("<f4").tobytes())
        (p/"calib.txt").write_text(f"width={w}\nheight={h}\nndisp=8\n")
    for archive, files in ARCHIVES.items():
        with zipfile.ZipFile(cache/archive,"w") as z:
            for file in files:
                for p in (root/"source").rglob(file):
                    z.write(p,p.relative_to(root/"source"))
    out = root / "result"
    cmd = [sys.executable, str(HERE/"run_middlebury_q.py"), "--root", str(root), "--output", str(out), "--download", "--scenes", "Adirondack", "Piano", "--stride", "2"]
    subprocess.run(cmd, check=True)
    manifest = json.loads((out/"manifest.json").read_text())
    assert manifest["status"] == "complete"
    result = {"synthetic_only": True, "runtime": manifest["runtime"], "tracks": {}}
    for track, expected in [("oracle",440),("frozen",460)]:
        s = json.loads((out/f"{track}-summary.json").read_text())
        assert s["physical_scenes"] == 2 and s["eligible"] == 460 and s["available"] == expected
        assert s["all"]["pooled"]["feature"]["mae"] < s["all"]["pooled"]["integer"]["mae"]
        result["tracks"][track] = {"eligible": s["eligible"], "available": s["available"], "mae": {k:v["mae"] for k,v in s["all"]["pooled"].items()}}
    assert subprocess.run(cmd,capture_output=True).returncode != 0
    (root/"trainingQ"/"Piano"/"disp0GTy.pfm").unlink()
    missing = [a for a in cmd if a != "--download"]
    missing[missing.index("--output")+1] = str(root/"missing_run")
    assert subprocess.run(missing,capture_output=True).returncode != 0 and not (root/"missing_run").exists()
    result["negative_checks"] = ["existing output rejected", "missing input rejected before output"]
    return result


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(run(Path(tmp)),indent=2))
