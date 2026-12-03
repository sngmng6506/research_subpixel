"""Read-only archive integrity check. No scientific experiment is executed."""
import argparse
import csv
import hashlib
from pathlib import Path, PurePosixPath
import re
import sys

HERE = Path(__file__).resolve().parent


def safe_path(root, rel):
    p = PurePosixPath(rel)
    if not rel or p.is_absolute() or '..' in p.parts or '\\' in rel:
        raise ValueError(f'Unsafe path: {rel!r}')
    target = (root / p).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes root: {rel!r}')
    return target


def check(root, rows):
    failed = 0
    for expected, rel in rows:
        p = safe_path(root, rel)
        if not p.is_file():
            print(f'MISSING {rel}')
            failed += 1
            continue
        with p.open('rb') as f:
            actual = hashlib.file_digest(f, 'sha256').hexdigest()
        if actual != expected:
            print(f'MISMATCH {rel}: {actual} != {expected}')
            failed += 1
    return failed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('bundle', 'repo'), required=True)
    p.add_argument('--root', type=Path, default=HERE,
                   help='Bundle root or experiments/archive directory')
    p.add_argument('--inputs', type=Path, help='Optional root containing files/ (all seven inventory entries)')
    a = p.parse_args()
    with (HERE / 'MANIFEST.tsv').open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        if reader.fieldnames != ['sha256', 'groups', 'bundle_path', 'repo_path']:
            raise ValueError('Invalid manifest header')
        records = list(reader)
    if not records:
        raise ValueError('Empty manifest')
    for field in ('bundle_path', 'repo_path'):
        paths = [r[field] for r in records if r[field] != '-']
        if len(paths) != len(set(paths)):
            raise ValueError(f'Duplicate manifest {field}')
    if any(not re.fullmatch('[0-9a-f]{64}', r['sha256']) or r['bundle_path'] == '-' for r in records):
        raise ValueError('Invalid manifest digest or path')
    key = 'bundle_path' if a.mode == 'bundle' else 'repo_path'
    rows = [(r['sha256'], r[key]) for r in records if r[key] != '-']
    bad = check(a.root, rows)
    print(f'{a.mode}: {len(rows)-bad}/{len(rows)} files match SHA-256; {len(records)-len(rows)} package-only entries not checked')
    if a.inputs is not None:
        items = [line.split(maxsplit=1) for line in (HERE / 'INPUT_SHA256SUMS').read_text().splitlines() if line.strip()]
        if not items or any(not re.fullmatch('[0-9a-f]{64}', h) for h, _ in items):
            raise ValueError('Invalid input inventory')
        input_bad = check(a.inputs, items)
        print(f'input inventory: {len(items)-input_bad}/{len(items)} files match SHA-256')
        bad += input_bad
    else:
        print('External data not checked (use --inputs).')
    return int(bad != 0)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, TypeError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        sys.exit(2)
