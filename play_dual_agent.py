"""Interactive Viser viewer for the dual-agent (lower-body PPO / upper-
body PPO) force-reactive carry policy -- e.g. model_3200_locked_reference.pt.

`play.py` (this project's existing single-agent play script, thin wrapper
around ``mjlab.scripts.play.main``) assumes ONE actor checkpoint; the
dual-agent architecture (``rl/multi_agent_runner.py``) has two separate
actors ("lower": legs+waist, "upper": arms) whose actions are composed
before every env.step() -- ``mjlab``'s stock play script has no hook for
that composition, so this is a small standalone script instead of a
``play.py`` flag.

Reuses ``mjlab``'s existing ``ViserPlayViewer`` UNCHANGED: it already
auto-creates a browser-based GUI panel for every active command term
(``env.command_manager.create_gui(...)``, called once per command term
in "Setup"), which already includes everything requested --
``UniformVelocityCommand`` (mjlab's own "twist" command) has "Enable" +
lin_vel_x/lin_vel_y/ang_vel_z sliders; this project's own
``BimanualHandPoseCommand`` ("hand_pose") has per-hand x/y/z target
sliders; this project's own ``HandForceFieldCommand`` ("hand_disturbance")
has a "Manual override" checkbox + per-hand Fx/Fy/Fz sliders (Newtons,
base frame) that fully replaces the trained curriculum/regime-sampled
disturbance for the focused env once enabled. No new UI code needed --
only the composed dual-agent ``policy`` callable ViserPlayViewer expects.

Run via (see pyproject.toml for the exact pixi task, or invoke directly):

    python play_dual_agent.py \\
        --checkpoint ./assets/dual_agent_checkpoints/model_3200_locked_reference.pt \\
        --num-envs 1

Then open the printed http://localhost:8080 (or whatever port viser
picks) in a browser -- the "Commands" folder in the GUI panel holds the
velocity/hand-position/hand-force sliders described above. Remember to
tick each command's "Enable"/"Manual override" checkbox -- unchecked,
the command keeps sampling from its trained regime instead of your
slider values.
"""
from __future__ import annotations

import argparse

import torch

import humanoid_carry_mjlab.registry  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

from humanoid_carry_mjlab.env_cfg_stage2 import (
    _add_dual_agent_observations,
    _add_dual_agent_rewards,
    unitree_g1_force_reactive_flat_env_cfg,
)
from humanoid_carry_mjlab.rl.multi_agent_runner import MultiAgentOnPolicyRunner, compose_action
from train_dual_agent import _agent_cfg_dict  # project-root script, not a package module


def build_dual_agent_train_cfg() -> dict:
    """Same construction used throughout this session's Track C scripts
    (e.g. run_one_condition.py) to build a MultiAgentOnPolicyRunner
    capable of loading a dual-agent checkpoint -- only actor/critic
    architecture matters for inference (algorithm hyperparameters are
    unused once .load()+.eval_mode() has run), so these values need only
    match the CHECKPOINT's own architecture, not retrain it."""
    base = unitree_g1_ppo_runner_cfg()
    return {
        "num_steps_per_env": 24,
        "max_iterations": 1,
        "save_interval": 1000,
        "logger": "tensorboard",
        "upload_model": False,
        "lower": _agent_cfg_dict(
            base, 0.8, 0.1, 1.0, 1e-4, 1e-4, 0.0, 0.0,
            base.algorithm.num_learning_epochs, base.algorithm.num_mini_batches,
        ),
        "upper": _agent_cfg_dict(
            base, 0.6, 0.1, 0.6, 1e-4, 1e-4, 0.0, 0.0,
            base.algorithm.num_learning_epochs, base.algorithm.num_mini_batches,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to a dual-agent .pt checkpoint (lower/upper keys).")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--viewer", choices=["viser", "native"], default="viser")
    args = parser.parse_args()

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    cfg = unitree_g1_force_reactive_flat_env_cfg(play=True)
    cfg.scene.num_envs = args.num_envs
    _add_dual_agent_observations(cfg)
    _add_dual_agent_rewards(cfg)
    # Interactive play: no automatic force/twist resampling fighting the
    # user's own slider control -- long resample windows so the manual
    # overrides (once enabled in the GUI) are what actually drives the
    # robot, not a trained regime resampling underneath them every few
    # seconds.
    cfg.commands["hand_pose"].torso_relative = True

    raw_env = ManagerBasedRlEnv(cfg=cfg, device=device)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=1.0)

    train_cfg = build_dual_agent_train_cfg()
    runner = MultiAgentOnPolicyRunner(env, train_cfg, log_dir=None, device=device)
    runner.load(args.checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
    runner.lower.eval_mode()
    runner.upper.eval_mode()

    def policy(obs) -> torch.Tensor:
        with torch.inference_mode():
            lower_action = runner.lower.actor(obs, stochastic_output=False)
            upper_action = runner.upper.actor(obs, stochastic_output=False)
            return compose_action(lower_action, upper_action)

    if args.viewer == "native":
        NativeMujocoViewer(env, policy).run()
    else:
        ViserPlayViewer(env, policy).run()


if __name__ == "__main__":
    main()
