#!/usr/bin/env python3
"""Check the standalone repo is wired up correctly.

    python scripts/smoke_test.py

Stage 1 (imports + assets) runs anywhere, including CPU-only machines.
Stage 2 (build and step an environment) needs a CUDA GPU, because mjlab
simulates through MuJoCo-Warp. On a CPU-only machine stage 2 is SKIPPED, not
failed -- that is the expected result on a laptop.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

TASK_MODULES = ['humanoid_carry_mjlab.registry', 'humanoid_carry_mjlab.mdp', 'humanoid_carry_mjlab.rl', 'humanoid_carry_mjlab.env_cfg_stage2', 'humanoid_carry_mjlab.env_cfg_archB']


def main() -> int:
    failures = []

    # -- stage 1: imports -----------------------------------------------------
    try:
        import mjlab  # noqa: F401
        print("  ok   mjlab imports")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL mjlab: {e}")
        return 1

    from g1_base.constants import G1_XML
    if G1_XML.exists():
        print(f"  ok   G1 assets present ({G1_XML})")
    else:
        print(f"  FAIL G1 assets missing at {G1_XML} -- run scripts/fetch_g1_assets.py")
        failures.append("assets")

    for mod in TASK_MODULES:
        try:
            __import__(mod)
            print(f"  ok   import {mod}")
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL import {mod}: {type(e).__name__}: {e}")
            failures.append(mod)

    # -- stage 2: build and step an env (GPU only) ---------------------------
    import torch
    if not torch.cuda.is_available():
        print("  skip environment construction -- no CUDA device "
              "(mjlab simulates through MuJoCo-Warp; this is expected on CPU)")
    else:
        try:
            from mjlab.envs import ManagerBasedRlEnv
            cfg = build_env_cfg()
            cfg.scene.num_envs = 2
            env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
            obs, _ = env.reset()
            for _ in range(3):
                env.step(torch.zeros(env.action_space.shape, device="cuda:0"))
            print(f"  ok   env built and stepped (obs groups: {list(obs.keys())})")
            env.close()
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL env construction: {type(e).__name__}: {e}")
            failures.append("env")

    print()
    if failures:
        print(f"FAILED: {', '.join(failures)}")
        return 1
    print("All checks passed.")
    return 0


def build_env_cfg():
    """Stage-2 force-reactive environment (the headline task)."""
    import humanoid_carry_mjlab.registry  # noqa: F401  (registers task ids)
    from humanoid_carry_mjlab.env_cfg_stage2 import unitree_g1_force_reactive_flat_env_cfg

    return unitree_g1_force_reactive_flat_env_cfg()


if __name__ == "__main__":
    sys.exit(main())
