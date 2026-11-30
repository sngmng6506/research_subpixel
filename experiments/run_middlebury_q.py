"""Run a development-only Middlebury Q local refinement experiment.
Download is optional; requires Python with Pillow and Node.js. Not Eval3 leaderboard.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import urllib.request
import zipfile

SCENES = ("Adirondack", "Jadeplant", "Motorcycle", "Piano", "Pipes", "Playroom", "Playtable", "Recycle", "Shelves", "Vintage")
ARCHIVES = {
    "MiddEval3-data-Q.zip": ("im0.png", "im1.png", "calib.txt"),
    "MiddEval3-GT0-Q.zip": ("disp0GT.pfm", "mask0nocc.png"),
    "MiddEval3-GTy-Q.zip": ("disp0GTy.pfm",),
}
BASE = "https://vision.middlebury.edu/stereo/submit3/zip/"
FILES = tuple(f for fs in ARCHIVES.values() for f in fs)
HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(root, scenes):
    cache = root / "archives"
    cache.mkdir(parents=True, exist_ok=True)
    for archive, names in ARCHIVES.items():
        path = cache / archive
        if not path.exists():
            tmp = path.with_suffix(".part")
            try:
                print("Downloading", archive, flush=True)
                with urllib.request.urlopen(BASE + archive, timeout=60) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                with zipfile.ZipFile(tmp) as z:
                    if z.testzip() is not None:
                        raise ValueError("corrupt archive " + archive)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        with zipfile.ZipFile(path) as z:
            for scene in scenes:
                for name in names:
                    suffix = ("trainingQ", scene, name)
                    matches = [info for info in z.infolist() if not info.is_dir() and PurePosixPath(info.filename).parts[-3:] == suffix]
                    if len(matches) != 1:
                        raise ValueError(f"expected one {suffix} in {archive}, found {len(matches)}")
                    target = root / "trainingQ" / scene / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    payload = z.read(matches[0])
                    if target.exists() and target.read_bytes() != payload:
                        raise ValueError(f"existing file differs from archive: {target}")
                    target.write_bytes(payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="directory containing trainingQ (or download destination)")
    p.add_argument("--output", type=Path, required=True, help="new output directory")
    p.add_argument("--download", action="store_true", help="download/cache official archives and extract selected development files")
    p.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--radius", type=int, default=2)
    p.add_argument("--max-y", type=float, default=.05)
    p.add_argument("--node", default="node")
    a = p.parse_args()
    if a.stride < 1 or a.radius < 1 or not 0 <= a.max_y < float("inf") or len(set(a.scenes)) != len(a.scenes):
        p.error("invalid evaluation settings or duplicate scenes")
    if a.output.exists():
        p.error("output must not exist (avoid mixing runs)")
    import PIL
    node_version = subprocess.check_output([a.node, "--version"], text=True).strip()
    if a.download:
        prepare(a.root, a.scenes)
    folders = {s: (a.root / "trainingQ" / s).resolve() for s in a.scenes}
    missing = [str(d / f) for d in folders.values() for f in FILES if not (d / f).is_file()]
    if missing:
        raise SystemExit("Missing inputs:\n" + "\n".join(missing))
    a.output.mkdir(parents=True)
    manifest = {"status": "running", "dataset": "caller-provided Middlebury-Q layout; identity not independently authenticated", "scenes": a.scenes,
                "settings": {"stride": a.stride, "radius": a.radius, "max_y": a.max_y, "max_offset": .5, "unit": "Q"},
                "runtime": {"python": sys.version.split()[0], "pillow": PIL.__version__, "node": node_version},
                "inputs": {s: {f: digest(d / f) for f in FILES} for s, d in folders.items()},
                "code": {f: digest(HERE / f) for f in ("stereo_refinement.mjs", "run_stereo_refinement.mjs", "aggregate_stereo_refinement.mjs", "run_stereo_aggregate.mjs", "run_middlebury_q.py")}}
    def save():
        (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    save()
    try:
        for track in ("oracle", "frozen"):
            paths = []
            for scene, folder in folders.items():
                out = a.output / f"{track}-{scene}.json"
                print(track, scene, flush=True)
                subprocess.run([a.node, str(HERE / "run_stereo_refinement.mjs"), str(folder), "--scene-id", scene,
                                "--vertical", "disp0GTy.pfm", "--unit", "Q", "--track", track,
                                "--stride", str(a.stride), "--radius", str(a.radius), "--max-y", str(a.max_y),
                                "--max-offset", "0.5", "--python", sys.executable, "--output", str(out)], check=True)
                paths.append(str(out))
            with (a.output / f"{track}-summary.json").open("w", encoding="utf-8") as dst:
                subprocess.run([a.node, str(HERE / "run_stereo_aggregate.mjs"), *paths], stdout=dst, check=True)
        manifest["status"] = "complete"
    except BaseException:
        manifest["status"] = "failed"
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
