# Policy rollout videos

**These are not in the repository yet.**

The rendered rollouts and the trained checkpoints they were produced from live
in gitignored `logs/` directories on the GPU workstation the training ran on,
not in version control. No rendered rollouts of the force-reactive policies were archived outside that machine.

Everything needed to regenerate them is here: two reference checkpoints are committed under `assets/dual_agent_checkpoints/`, and `eval/visual_eval.py` renders a policy to video.

Rendering requires a CUDA GPU — mjlab simulates through MuJoCo-Warp, so it will
not run on a CPU-only machine.
