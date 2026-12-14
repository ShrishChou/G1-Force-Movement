"""Training runner with force-estimator ONNX export."""

from __future__ import annotations

import os

import torch
from mjlab.rl.runner import MjlabOnPolicyRunner
from rsl_rl.env import VecEnv
from torch import nn

from humanoid_carry_mjlab.rl.checkpoint_loading import (
    describe_obs_growth_merge,
    merge_obs_growth_state_dict,
)
from humanoid_carry_mjlab.rl.force_estimator_ppo import ForceEstimatorPPO, clamp_actor_action_std


def _actor_obs_dim(state_dict: dict) -> int | None:
    weight = state_dict.get("mlp.0.weight")
    if weight is None:
        return None
    return int(weight.shape[1])


class BimanualReachOnPolicyRunner(MjlabOnPolicyRunner):
    """Stage-1 runner: fine-tune locomotion checkpoints with wider actor/critic obs."""

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        loaded_dict = torch.load(path, map_location=map_location, weights_only=False)
        self._migrate_legacy_checkpoint(loaded_dict, path)

        actor_sd = loaded_dict.get("actor_state_dict", {})
        critic_sd = loaded_dict.get("critic_state_dict", {})
        if actor_sd:
            current_actor = self.alg.get_policy().state_dict()
            print(describe_obs_growth_merge(actor_sd, current_actor, label="Actor"))
            loaded_dict["actor_state_dict"] = merge_obs_growth_state_dict(actor_sd, current_actor)
        if critic_sd and hasattr(self.alg, "_raw_critic"):
            current_critic = self.alg._raw_critic.state_dict()
            print(describe_obs_growth_merge(critic_sd, current_critic, label="Critic"))
            loaded_dict["critic_state_dict"] = merge_obs_growth_state_dict(critic_sd, current_critic)

        if load_cfg is None:
            load_cfg = {
                "actor": True,
                "critic": True,
                "optimizer": False,
                "iteration": False,
                "rnd": True,
            }
        else:
            load_cfg = dict(load_cfg)
            load_cfg.setdefault("optimizer", False)
            load_cfg.setdefault("iteration", False)

        print("[INFO] Partial checkpoint load for observation growth " "(optimizer + iteration reset; strict=False).")
        load_iteration = self.alg.load(loaded_dict, load_cfg, strict=False)
        if load_iteration:
            self.current_learning_iteration = loaded_dict["iter"]

        infos = loaded_dict.get("infos")
        if infos and "env_state" in infos:
            self.env.unwrapped.common_step_counter = infos["env_state"]["common_step_counter"]
        return infos

    @staticmethod
    def _migrate_legacy_checkpoint(loaded_dict: dict, path: str) -> None:
        if "model_state_dict" not in loaded_dict:
            actor_sd = loaded_dict.get("actor_state_dict", {})
            if "std" in actor_sd:
                actor_sd["distribution.std_param"] = actor_sd.pop("std")
            if "log_std" in actor_sd:
                actor_sd["distribution.log_std_param"] = actor_sd.pop("log_std")
            return

        print(f"Detected legacy checkpoint at {path}. Migrating to new format...")
        model_state_dict = loaded_dict.pop("model_state_dict")
        actor_state_dict: dict[str, torch.Tensor] = {}
        critic_state_dict: dict[str, torch.Tensor] = {}

        for key, value in model_state_dict.items():
            if key.startswith("actor."):
                actor_state_dict[key.replace("actor.", "mlp.")] = value
            elif key.startswith("actor_obs_normalizer."):
                actor_state_dict[key.replace("actor_obs_normalizer.", "obs_normalizer.")] = value
            elif key in ["std", "log_std"]:
                actor_state_dict[key] = value

            if key.startswith("critic."):
                critic_state_dict[key.replace("critic.", "mlp.")] = value
            elif key.startswith("critic_obs_normalizer."):
                critic_state_dict[key.replace("critic_obs_normalizer.", "obs_normalizer.")] = value

        loaded_dict["actor_state_dict"] = actor_state_dict
        loaded_dict["critic_state_dict"] = critic_state_dict
        BimanualReachOnPolicyRunner._migrate_legacy_checkpoint(loaded_dict, path)


class _OnnxForcePolicy(nn.Module):
    """Exports actor actions and per-hand force estimates for deployment."""

    def __init__(self, actor, estimator) -> None:
        super().__init__()
        self.policy = actor.as_onnx(verbose=False)
        self.estimator = estimator

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        actions = self.policy(obs)
        f_hat = self.estimator.predict_from_actor_obs(obs)
        return actions, f_hat


class ForceReactiveOnPolicyRunner(MjlabOnPolicyRunner):
    """Stage-2 runner: policy ONNX includes ``actions`` and ``f_hat_ext`` outputs."""

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
    ) -> None:
        super().__init__(env, train_cfg, log_dir, device)

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        loaded_dict = torch.load(path, map_location=map_location, weights_only=False)
        BimanualReachOnPolicyRunner._migrate_legacy_checkpoint(loaded_dict, path)

        actor_sd = loaded_dict.get("actor_state_dict", {})
        critic_sd = loaded_dict.get("critic_state_dict", {})
        same_obs_dim = False
        if actor_sd:
            current_actor = self.alg.get_policy().state_dict()
            print(describe_obs_growth_merge(actor_sd, current_actor, label="Actor"))
            ckpt_dim = _actor_obs_dim(actor_sd)
            cur_dim = _actor_obs_dim(current_actor)
            same_obs_dim = ckpt_dim is not None and ckpt_dim == cur_dim
            loaded_dict["actor_state_dict"] = merge_obs_growth_state_dict(actor_sd, current_actor)
        if critic_sd and hasattr(self.alg, "_raw_critic"):
            current_critic = self.alg._raw_critic.state_dict()
            print(describe_obs_growth_merge(critic_sd, current_critic, label="Critic"))
            loaded_dict["critic_state_dict"] = merge_obs_growth_state_dict(critic_sd, current_critic)

        # A pre-grown checkpoint (e.g. a manual history-length transplant) can
        # have same_obs_dim=True without an optimizer_state_dict at all -- the
        # dim match alone isn't sufficient evidence of a real same-shape resume.
        can_restore_optimizer = same_obs_dim and "optimizer_state_dict" in loaded_dict
        if os.environ.get("CARRY_RESET_OPTIMIZER", "0") == "1":     # matched warm starts (R7): every variant resets
            can_restore_optimizer = False                           # Adam, whether or not its observations grew

        # Same-obs Stage-2 continuation: restore Adam moments so resume isn't a
        # soft cold start. Obs-growth transfers (Stage-1→2) still skip optimizer.
        if load_cfg is None:
            load_cfg = {
                "actor": True,
                "critic": True,
                "optimizer": can_restore_optimizer,
                "iteration": False,
                "rnd": True,
            }
        else:
            load_cfg = dict(load_cfg)
            load_cfg.setdefault("optimizer", can_restore_optimizer)
            load_cfg.setdefault("iteration", False)

        if can_restore_optimizer and load_cfg.get("optimizer"):
            print("[INFO] Same observation dim — restoring optimizer state from checkpoint.")
        else:
            print(
                "[INFO] Partial checkpoint load for observation growth " "(optimizer + iteration reset; strict=False)."
            )
        load_iteration = self.alg.load(loaded_dict, load_cfg, strict=False)
        if load_iteration:
            self.current_learning_iteration = loaded_dict["iter"]

        # Do NOT restore Stage-1 common_step_counter — it would skip the force
        # curriculum and re-play millions of locomotion steps into Stage-2 DR clocks.
        # Fall-gated curriculum uses CARRY_FORCE_CURRICULUM_START + burn-in instead.
        print(
            "[INFO] Force curriculum env step counter ignored; gated curriculum "
            "starts at CARRY_FORCE_CURRICULUM_START with fall-EMA burn-in."
        )

        mean_std = clamp_actor_action_std(self.alg.get_policy())
        if mean_std is not None:
            dist = self.alg.get_policy().distribution
            print(
                f"[INFO] Action std clamped to [{dist.std_range[0]:.3g}, "
                f"{dist.std_range[1]:.3g}]; mean after load clamp = {mean_std:.3f}."
            )

        infos = loaded_dict.get("infos")
        curriculum_state = infos.get("hand_disturbance_curriculum_state") if infos else None
        term = self._hand_disturbance_term()
        if curriculum_state is not None and term is not None:
            term.load_curriculum_state_dict(curriculum_state)
            print(
                f"[INFO] Restored hand-disturbance curriculum state from checkpoint: "
                f"curriculum_scale={curriculum_state['curriculum_scale_value']:.3f}, "
                f"fall_rate_ema={curriculum_state['fall_rate_ema']:.3f} "
                "(resume continues the climb instead of restarting from scratch)."
            )
        elif term is not None:
            print(
                "[INFO] No saved hand-disturbance curriculum state in this checkpoint "
                "(older checkpoint, or a Stage-1→2 transfer) — starting curriculum "
                "from CARRY_FORCE_CURRICULUM_START with the normal fall-EMA burn-in."
            )
        return infos

    def _hand_disturbance_term(self):
        try:
            return self.env.unwrapped.command_manager.get_term("hand_disturbance")
        except (AttributeError, KeyError):
            return None

    def save(self, path: str, infos: dict | None = None) -> None:
        term = self._hand_disturbance_term()
        if term is not None:
            infos = {**(infos or {}), "hand_disturbance_curriculum_state": term.curriculum_state_dict()}
        super().save(path, infos)

    def export_policy_to_onnx(
        self,
        path: str,
        filename: str = "policy.onnx",
        verbose: bool = False,
    ) -> None:
        alg = self.alg
        if not isinstance(alg, ForceEstimatorPPO) or alg.estimator is None:
            super().export_policy_to_onnx(path, filename, verbose=verbose)
            return

        os.makedirs(path, exist_ok=True)
        model = _OnnxForcePolicy(alg.get_policy(), alg.estimator)
        model.to("cpu")
        model.eval()

        obs_dim = alg.get_policy().input_size
        dummy_obs = torch.zeros(1, obs_dim)
        torch.onnx.export(
            model,
            dummy_obs,
            os.path.join(path, filename),
            export_params=True,
            opset_version=18,
            verbose=verbose,
            input_names=["obs"],
            output_names=["actions", "f_hat_ext"],
            dynamic_axes={},
            dynamo=False,
        )
