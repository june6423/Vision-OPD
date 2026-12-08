"""Write MANIFEST.json: path, bytes and sha256 of each file under the run directory."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    paths = []
    for root, dirs, files in os.walk(a.out):
        dirs.sort()
        for name in sorted(files):
            full = os.path.join(root, name)
            rel = os.path.relpath(full, a.out)
            if rel != "MANIFEST.json" and os.path.isfile(full) and not os.path.islink(full):
                paths.append(full)
    with ProcessPoolExecutor(max_workers=16) as pool:
        digests = list(pool.map(sha256, paths, chunksize=16))
    entries = [{"path": os.path.relpath(p, a.out), "bytes": os.path.getsize(p), "sha256": d} for p, d in zip(paths, digests)]
    with open(os.path.join(a.out, "MANIFEST.json"), "w") as f:
        json.dump({"files": entries, "count": len(entries)}, f, indent=1)


if __name__ == "__main__":
    main()
