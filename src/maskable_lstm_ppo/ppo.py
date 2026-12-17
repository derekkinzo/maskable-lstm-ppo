from typing import Any, ClassVar

import torch as th
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.maskable.distributions import MaskableDistribution, make_masked_proba_distribution
from sb3_contrib.common.recurrent.policies import RecurrentMultiInputActorCriticPolicy
from stable_baselines3.common.policies import BasePolicy

from maskable_lstm_ppo.wrapper import MASK_KEY, mask_size


class MaskableLstmPolicy(RecurrentMultiInputActorCriticPolicy):
    """``RecurrentMultiInputActorCriticPolicy`` that masks its actions with the observation's ``"action_mask"``.

    The mask travels with the observation, so the recurrent rollout buffer stores and pads it like any
    other key, and each update replays the mask each action was sampled under. The parent's entry points
    all end in ``_get_action_dist_from_latent``, which takes no mask, so each one stores the batch's mask
    first, and building the distribution clears it. A padded row's mask is all zeros, which gives a finite
    uniform distribution; ``RecurrentPPO`` leaves those rows out of the loss.
    """

    def __init__(self, observation_space: spaces.Dict, action_space: spaces.Space, *args: Any, **kwargs: Any) -> None:
        mask_space = getattr(observation_space, "spaces", {}).get(MASK_KEY)
        if mask_space is None:
            raise ValueError(f"the observation has no {MASK_KEY!r} key: wrap the env in ActionMaskObservation")
        if mask_space.shape != (mask_size(action_space),):
            raise ValueError(f"{MASK_KEY!r} has shape {mask_space.shape}, the action space needs ({mask_size(action_space)},)")
        super().__init__(observation_space, action_space, *args, **kwargs)
        # The same action layer as the parent's categorical distributions build.
        self.action_dist = make_masked_proba_distribution(action_space)
        self._mask: th.Tensor | None = None

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor) -> MaskableDistribution:  # type: ignore[override]
        if self._mask is None:
            raise RuntimeError("no action mask stored; call forward, get_distribution or evaluate_actions")
        distribution = self.action_dist.proba_distribution(action_logits=self.action_net(latent_pi))
        distribution.apply_masking(self._mask)
        self._mask = None
        return distribution

    def forward(self, obs, lstm_states, episode_starts, deterministic=False):  # type: ignore[no-untyped-def]
        self._mask = obs[MASK_KEY] > 0.5
        return super().forward(obs, lstm_states, episode_starts, deterministic)

    def get_distribution(self, obs, lstm_states, episode_starts):  # type: ignore[no-untyped-def]
        self._mask = obs[MASK_KEY] > 0.5
        return super().get_distribution(obs, lstm_states, episode_starts)

    def evaluate_actions(self, obs, *args, **kwargs):  # type: ignore[no-untyped-def]
        self._mask = obs[MASK_KEY] > 0.5
        return super().evaluate_actions(obs, *args, **kwargs)


class MaskableRecurrentPPO(RecurrentPPO):
    """``RecurrentPPO`` with ``MaskableLstmPolicy``: no masked action is taken in rollouts or returned by
    ``predict``, and each update replays the mask each action was sampled under.

    The env must put its mask into the observation, as ``ActionMaskObservation`` does.
    """

    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {"MultiInputLstmPolicy": MaskableLstmPolicy}

    def _setup_model(self) -> None:
        if not issubclass(self.policy_class, MaskableLstmPolicy):
            raise TypeError("MaskableRecurrentPPO needs a MaskableLstmPolicy; other policies ignore the mask")
        super()._setup_model()
