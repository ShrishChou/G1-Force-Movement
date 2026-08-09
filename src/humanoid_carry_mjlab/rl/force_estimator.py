"""Force estimator trained with privileged sim supervision (UniFP / ForceControl)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.modules import MLP, EmpiricalNormalization
from tensordict import TensorDict


class ForceEstimator(nn.Module):
    """Predicts per-hand external wrench from policy observations.

    At deployment, only the predictor runs on actor observations — the same
    inputs available on hardware (no wrist F/T sensors).
    """

    def __init__(
        self,
        num_states: int,
        obs_groups: dict[str, list[str]],
        num_outputs: int = 6,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        activation: str = "elu",
        state_normalization: bool = True,
        learning_rate: float = 1e-3,
        loss_coef: float = 1.0,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.num_states = num_states
        self.obs_groups = obs_groups
        self.num_outputs = num_outputs
        self.loss_coef = loss_coef
        self.device = device

        if state_normalization:
            self.state_normalizer = EmpiricalNormalization(shape=[num_states], until=int(1.0e8)).to(device)
        else:
            self.state_normalizer = nn.Identity()

        self.predictor = MLP(num_states, num_outputs, hidden_dims, activation).to(device)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=learning_rate)

    def get_state(self, obs: TensorDict) -> torch.Tensor:
        obs_list = [obs[group] for group in self.obs_groups["estimator_state"]]
        return torch.cat(obs_list, dim=-1)

    def get_target(self, obs: TensorDict) -> torch.Tensor:
        obs_list = [obs[group] for group in self.obs_groups["estimator_target"]]
        return torch.cat(obs_list, dim=-1)

    def predict(self, obs: TensorDict) -> torch.Tensor:
        state = self.state_normalizer(self.get_state(obs))
        return self.predictor(state)

    def predict_from_actor_obs(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """Deploy path: flat actor observation vector in, F_hat out."""
        state = self.state_normalizer(actor_obs)
        return self.predictor(state)

    def compute_loss(self, obs: TensorDict) -> torch.Tensor:
        pred = self.predict(obs)
        target = self.get_target(obs).detach()
        return nn.functional.mse_loss(pred, target)

    def update_normalization(self, obs: TensorDict) -> None:
        if isinstance(self.state_normalizer, EmpiricalNormalization):
            self.state_normalizer.update(self.get_state(obs))


# Hard physical safety bound for any log-compressed (log1p/expm1) magnitude
# head. expm1 is exponential: a modest, bounded-looking error in log-space
# (e.g. predicting 12.6 instead of ~3) becomes a catastrophic, unbounded
# error once exponentiated back to real units (expm1(12.6) =~ 308,620N,
# vs. a true force range that never exceeds FORCE_CMD_RANGE_N=40N).
# Confirmed (2026-07-17, PLAN_LOG.md) this isn't a training bug -- a tiny
# fraction of severely out-of-distribution inputs (rare fall/collision-
# adjacent states) push the raw log-magnitude prediction far outside its
# training range, and the SAME exponential compression originally adopted
# to handle heavy-tailed force targets (Step 0's physics-only check)
# reintroduces a heavy tail of its own on OOD inputs. Clamping in LOG SPACE
# (before expm1), not on the reconstructed output, is the principled fix --
# it bounds what expm1 can ever be asked to compute at all, rather than
# computing an astronomical intermediate value and truncating it after.
_MAX_FORCE_MAGNITUDE_N = (
    80.0  # 2x FORCE_CMD_RANGE_N -- generous safety margin, still categorically rules out absurd values
)
_MAX_LOG_MAGNITUDE = float(torch.log1p(torch.tensor(_MAX_FORCE_MAGNITUDE_N)))


def _reconstruct_magnitude(log_mag: torch.Tensor) -> torch.Tensor:
    return torch.expm1(log_mag.clamp(max=_MAX_LOG_MAGNITUDE)).clamp(min=0)


def _make_trunk(
    input_dim: int, hidden_dims: tuple[int, ...] | list[int], dropout: float = 0.0
) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    prev = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ELU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    return nn.Sequential(*layers), prev


class SeparateTrunkForceEstimator(nn.Module):
    """Two-head (direction + magnitude) force estimator with fully separate
    trunks -- no shared parameters between the two pathways.

    Confirmed (2026-07-17, PLAN_LOG.md) to beat both the plain single-shared-
    trunk estimator and a shared-trunk-with-regularization variant on
    cross-talk leak ratio, L/R correlation, and per-hand magnitude R^2
    simultaneously. An oracle-direction check confirmed the architecture
    itself is sound: the only remaining gap in coupled-regime (common/diff-
    mode) reconstruction is downstream of direction's own accuracy
    (~0.45 avg cosine similarity), not a combination bug. Direction's trunk
    carries dropout + weight decay (only on its own parameters, via a
    separate optimizer param group) since it needs regularization to
    generalize; magnitude's trunk stays unregularized since it was never
    overfitting and dropout on a SHARED trunk was what broke cross-talk in
    an earlier variant -- see PLAN_LOG.md for the elimination chain.
    """

    def __init__(
        self,
        num_states: int,
        obs_groups: dict[str, list[str]],
        num_outputs: int = 6,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        dir_dropout: float = 0.3,
        dir_weight_decay: float = 1e-2,
        state_normalization: bool = True,
        learning_rate: float = 1e-3,
        loss_coef: float = 1.0,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        if num_outputs != 6:
            raise ValueError("SeparateTrunkForceEstimator assumes 2 hands x 3D force (num_outputs=6).")
        self.num_states = num_states
        self.obs_groups = obs_groups
        self.num_outputs = num_outputs
        self.loss_coef = loss_coef
        self.device = device

        if state_normalization:
            self.state_normalizer = EmpiricalNormalization(shape=[num_states], until=int(1.0e8)).to(device)
        else:
            self.state_normalizer = nn.Identity()

        self.mag_trunk, mag_out = _make_trunk(num_states, hidden_dims)
        self.magnitude_head = nn.Linear(mag_out, 2)
        self.dir_trunk, dir_out = _make_trunk(num_states, hidden_dims, dropout=dir_dropout)
        self.direction_head = nn.Linear(dir_out, 6)
        self.to(device)

        dir_params = list(self.dir_trunk.parameters()) + list(self.direction_head.parameters())
        mag_params = list(self.mag_trunk.parameters()) + list(self.magnitude_head.parameters())
        self.optimizer = torch.optim.Adam(
            [
                {"params": dir_params, "weight_decay": dir_weight_decay},
                {"params": mag_params, "weight_decay": 0.0},
            ],
            lr=learning_rate,
        )

    def forward_heads(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mag_feat = self.mag_trunk(state)
        dir_feat = self.dir_trunk(state)
        log_mag = self.magnitude_head(mag_feat)
        dir_raw = self.direction_head(dir_feat)
        dir_left = F.normalize(dir_raw[:, :3], dim=-1, eps=1e-6)
        dir_right = F.normalize(dir_raw[:, 3:], dim=-1, eps=1e-6)
        return dir_left, dir_right, log_mag

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Assumes ``state`` is already normalized (offline-eval convention)."""
        dir_left, dir_right, log_mag = self.forward_heads(state)
        mag_left = _reconstruct_magnitude(log_mag[:, 0:1])
        mag_right = _reconstruct_magnitude(log_mag[:, 1:2])
        return torch.cat([dir_left * mag_left, dir_right * mag_right], dim=-1)

    def get_state(self, obs: TensorDict) -> torch.Tensor:
        obs_list = [obs[group] for group in self.obs_groups["estimator_state"]]
        return torch.cat(obs_list, dim=-1)

    def get_target(self, obs: TensorDict) -> torch.Tensor:
        obs_list = [obs[group] for group in self.obs_groups["estimator_target"]]
        return torch.cat(obs_list, dim=-1)

    def predict(self, obs: TensorDict) -> torch.Tensor:
        state = self.state_normalizer(self.get_state(obs))
        return self.forward(state)

    def predict_from_actor_obs(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """Deploy path: flat actor observation vector in, F_hat out."""
        state = self.state_normalizer(actor_obs)
        return self.forward(state)

    def compute_loss(self, obs: TensorDict, mag_eps: float = 0.1) -> torch.Tensor:
        state = self.state_normalizer(self.get_state(obs))
        dir_left_pred, dir_right_pred, log_mag_pred = self.forward_heads(state)
        target = self.get_target(obs).detach()
        f_left, f_right = target[:, :3], target[:, 3:]
        mag_left_true = torch.norm(f_left, dim=-1)
        mag_right_true = torch.norm(f_right, dim=-1)
        dir_left_true = f_left / (mag_left_true.unsqueeze(-1) + 1e-6)
        dir_right_true = f_right / (mag_right_true.unsqueeze(-1) + 1e-6)
        mask_left = (mag_left_true > mag_eps).float()
        mask_right = (mag_right_true > mag_eps).float()
        cos_left = (dir_left_pred * dir_left_true).sum(-1)
        cos_right = (dir_right_pred * dir_right_true).sum(-1)
        dir_loss = ((1 - cos_left) * mask_left).sum() / (mask_left.sum() + 1e-6) + (
            (1 - cos_right) * mask_right
        ).sum() / (mask_right.sum() + 1e-6)
        log_mag_true = torch.stack([torch.log1p(mag_left_true), torch.log1p(mag_right_true)], dim=-1)
        mag_loss = F.huber_loss(log_mag_pred, log_mag_true, delta=1.0)
        return mag_loss + dir_loss

    def update_normalization(self, obs: TensorDict) -> None:
        if isinstance(self.state_normalizer, EmpiricalNormalization):
            self.state_normalizer.update(self.get_state(obs))


class SharedTrunkRegularizedForceEstimator(nn.Module):
    """Two-head (direction + magnitude) force estimator with a SINGLE shared
    trunk, dropout applied throughout (regularizes both heads together).

    Confirmed (2026-07-17, PLAN_LOG.md) to destroy cross-talk disentanglement
    relative to separate trunks (leak ratio ~0.96-0.99, near-total leakage)
    -- included here as a production-quality candidate anyway because it won
    decisively on typical-case coupled-regime (diff/common-mode) R^2 once
    both variants were re-benchmarked on a fresh, non-stale validation set
    with the log-magnitude tail-blowup artifact corrected via
    ``_reconstruct_magnitude``'s clamp. The cross-talk cost is real and
    unresolved -- this class exists so the carry-regime architecture
    decision can be made with both real candidates at equal (clamped,
    production) footing, not to declare a winner on its own.
    """

    def __init__(
        self,
        num_states: int,
        obs_groups: dict[str, list[str]],
        num_outputs: int = 6,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        dropout: float = 0.3,
        weight_decay: float = 1e-2,
        state_normalization: bool = True,
        learning_rate: float = 1e-3,
        loss_coef: float = 1.0,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        if num_outputs != 6:
            raise ValueError("SharedTrunkRegularizedForceEstimator assumes 2 hands x 3D force (num_outputs=6).")
        self.num_states = num_states
        self.obs_groups = obs_groups
        self.num_outputs = num_outputs
        self.loss_coef = loss_coef
        self.device = device

        if state_normalization:
            self.state_normalizer = EmpiricalNormalization(shape=[num_states], until=int(1.0e8)).to(device)
        else:
            self.state_normalizer = nn.Identity()

        self.trunk, trunk_out = _make_trunk(num_states, hidden_dims, dropout=dropout)
        self.direction_head = nn.Linear(trunk_out, 6)
        self.magnitude_head = nn.Linear(trunk_out, 2)
        self.to(device)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def forward_heads(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.trunk(state)
        log_mag = self.magnitude_head(feat)
        dir_raw = self.direction_head(feat)
        dir_left = F.normalize(dir_raw[:, :3], dim=-1, eps=1e-6)
        dir_right = F.normalize(dir_raw[:, 3:], dim=-1, eps=1e-6)
        return dir_left, dir_right, log_mag

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Assumes ``state`` is already normalized (offline-eval convention)."""
        dir_left, dir_right, log_mag = self.forward_heads(state)
        mag_left = _reconstruct_magnitude(log_mag[:, 0:1])
        mag_right = _reconstruct_magnitude(log_mag[:, 1:2])
        return torch.cat([dir_left * mag_left, dir_right * mag_right], dim=-1)

    def get_state(self, obs: TensorDict) -> torch.Tensor:
        obs_list = [obs[group] for group in self.obs_groups["estimator_state"]]
        return torch.cat(obs_list, dim=-1)

    def get_target(self, obs: TensorDict) -> torch.Tensor:
        obs_list = [obs[group] for group in self.obs_groups["estimator_target"]]
        return torch.cat(obs_list, dim=-1)

    def predict(self, obs: TensorDict) -> torch.Tensor:
        state = self.state_normalizer(self.get_state(obs))
        return self.forward(state)

    def predict_from_actor_obs(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """Deploy path: flat actor observation vector in, F_hat out."""
        state = self.state_normalizer(actor_obs)
        return self.forward(state)

    def compute_loss(self, obs: TensorDict, mag_eps: float = 0.1) -> torch.Tensor:
        state = self.state_normalizer(self.get_state(obs))
        dir_left_pred, dir_right_pred, log_mag_pred = self.forward_heads(state)
        target = self.get_target(obs).detach()
        f_left, f_right = target[:, :3], target[:, 3:]
        mag_left_true = torch.norm(f_left, dim=-1)
        mag_right_true = torch.norm(f_right, dim=-1)
        dir_left_true = f_left / (mag_left_true.unsqueeze(-1) + 1e-6)
        dir_right_true = f_right / (mag_right_true.unsqueeze(-1) + 1e-6)
        mask_left = (mag_left_true > mag_eps).float()
        mask_right = (mag_right_true > mag_eps).float()
        cos_left = (dir_left_pred * dir_left_true).sum(-1)
        cos_right = (dir_right_pred * dir_right_true).sum(-1)
        dir_loss = ((1 - cos_left) * mask_left).sum() / (mask_left.sum() + 1e-6) + (
            (1 - cos_right) * mask_right
        ).sum() / (mask_right.sum() + 1e-6)
        log_mag_true = torch.stack([torch.log1p(mag_left_true), torch.log1p(mag_right_true)], dim=-1)
        mag_loss = F.huber_loss(log_mag_pred, log_mag_true, delta=1.0)
        return mag_loss + dir_loss

    def update_normalization(self, obs: TensorDict) -> None:
        if isinstance(self.state_normalizer, EmpiricalNormalization):
            self.state_normalizer.update(self.get_state(obs))


def resolve_force_estimator_config(
    alg_cfg: dict,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
) -> dict:
    """Inject resolved dimensions into ``estimator_cfg``."""
    if alg_cfg.get("estimator_cfg") is None:
        return alg_cfg

    num_state = sum(obs[g].shape[-1] for g in obs_groups["estimator_state"])
    num_target = sum(obs[g].shape[-1] for g in obs_groups["estimator_target"])

    alg_cfg["estimator_cfg"]["num_states"] = num_state
    alg_cfg["estimator_cfg"]["num_outputs"] = num_target
    alg_cfg["estimator_cfg"]["obs_groups"] = obs_groups
    return alg_cfg
