"""Play back a trained static-carry policy. Run via:

    python play.py \\
        Humanoid-Carry-Stand-Flat-Unitree-G1 \\
        --checkpoint-file logs/rsl_rl/humanoid_carry_stand/<run>/model_XXXX.pt \\
        --viewer viser --num-envs 1
"""

import humanoid_carry_mjlab.registry  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.scripts.play import main

if __name__ == "__main__":
    main()
