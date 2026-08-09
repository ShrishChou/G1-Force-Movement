#!/usr/bin/env python3
"""Copy the Unitree G1 MJCF + meshes out of the installed mjlab package.

    python scripts/fetch_g1_assets.py

The G1 model is not vendored here. It ships inside mjlab's asset zoo, so this
script just locates the installed copy and places it where `g1_base.constants`
expects it (`assets/robots/unitree_g1_mjlab/g1.xml`). Run it once after
installing dependencies.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "assets" / "robots" / "unitree_g1_mjlab"


def main() -> int:
    try:
        import mjlab
    except ImportError:
        print("mjlab is not installed. Run `pip install -e .` first.", file=sys.stderr)
        return 1

    src = Path(mjlab.__file__).parent / "asset_zoo" / "robots" / "unitree_g1" / "xmls"
    if not src.is_dir():
        print(f"Could not find the G1 asset zoo at {src}.\n"
              "The mjlab layout may have changed -- locate g1.xml in your mjlab "
              "install and copy that directory to:\n"
              f"  {DEST}", file=sys.stderr)
        return 1

    DEST.mkdir(parents=True, exist_ok=True)
    n = 0
    for item in src.iterdir():
        target = DEST / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
        n += 1

    if not (DEST / "g1.xml").exists():
        print(f"Copied {n} entries but g1.xml is missing from {DEST}.", file=sys.stderr)
        return 1

    print(f"G1 assets ready at {DEST} ({n} entries copied).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
