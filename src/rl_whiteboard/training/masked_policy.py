"""PPO policy that masks illegal actions and reads the target adjacency."""

import torch as th
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from torch import nn

from rl_whiteboard.envs.whiteboard_env import MAX_NODES, N_ACTIONS, N_CELLS, OBS_SIZE

_EDGE_SLOTS = MAX_NODES * MAX_NODES
CORRECT_EDGE_START = N_CELLS + 3 * MAX_NODES
CORRECT_EDGE_END = CORRECT_EDGE_START + _EDGE_SLOTS


class TargetEdgePolicy(MaskableActorCriticPolicy):
    """Actor-critic with invalid-action masking and a learned edge residual.

    Placement logits come from the MLP. Connection logits are
    ``edge_gain`` times the target-adjacency bit with the same parent/child
    index. ``edge_gain`` starts at 0, so those logits begin tied, and PPO
    trains it with the rest of the policy. The environment still records an
    edge only when the selected action is a connection.
    """

    def _build(self, lr_schedule) -> None:
        if self.observation_space.shape != (OBS_SIZE,):
            raise ValueError("TargetEdgePolicy observation size does not match the environment")
        if int(self.action_space.n) != N_ACTIONS:
            raise ValueError("TargetEdgePolicy action size does not match the environment")
        self.edge_gain = nn.Parameter(th.zeros(1))
        super()._build(lr_schedule)

    def _logits(self, obs: th.Tensor, latent_pi: th.Tensor) -> th.Tensor:
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        placement = self.action_net(latent_pi)
        bits = obs[:, CORRECT_EDGE_START:CORRECT_EDGE_END].to(dtype=placement.dtype)
        if bits.shape[0] != placement.shape[0]:
            raise ValueError("Observation batch does not match the actor batch")
        # Replace the edge logits. Adding them would let a memorized chain
        # action cancel the target bit.
        return th.cat([placement[:, :N_CELLS], self.edge_gain * bits], dim=1)

    def _distribution_from(self, obs: th.Tensor, latent_pi: th.Tensor):
        return self.action_dist.proba_distribution(action_logits=self._logits(obs, latent_pi))

    def forward(self, obs, deterministic: bool = False, action_masks=None):
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
        distribution = self._distribution_from(obs, latent_pi)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, self.value_net(latent_vf), log_prob

    def evaluate_actions(self, obs, actions, action_masks=None):
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
        distribution = self._distribution_from(obs, latent_pi)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        return self.value_net(latent_vf), distribution.log_prob(actions), distribution.entropy()

    def get_distribution(self, obs, action_masks=None):
        features = super().extract_features(obs, self.pi_features_extractor)
        latent_pi = self.mlp_extractor.forward_actor(features)
        distribution = self._distribution_from(obs, latent_pi)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        return distribution
