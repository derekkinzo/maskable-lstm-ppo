from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

MASK_KEY = "action_mask"
OBS_KEY = "observation"


def mask_size(action_space: spaces.Space) -> int:
    """The length of a flat action mask for ``action_space``."""
    if isinstance(action_space, spaces.Discrete):
        return int(action_space.n)
    if isinstance(action_space, spaces.MultiDiscrete):
        return int(action_space.nvec.sum())
    raise NotImplementedError(f"masks for {type(action_space).__name__} action spaces are not supported")


class ActionMaskObservation(gym.ObservationWrapper):
    """Puts the env's action mask into the observation, under ``"action_mask"``.

    The mask comes from ``mask_fn(env)``, or from ``env.action_masks()`` without one, as with
    sb3-contrib's ``ActionMasker``. A ``Dict`` observation gains the key; any other observation
    becomes ``{"observation": obs, "action_mask": mask}``.

    :param env: the environment to wrap
    :param mask_fn: a function returning the env's mask: one boolean per action, or per
        sub-action of a ``MultiDiscrete`` space, concatenated
    """

    def __init__(self, env: gym.Env, mask_fn: Callable[[gym.Env], np.ndarray] | None = None) -> None:
        super().__init__(env)
        self._mask_fn = mask_fn
        mask_space = spaces.Box(0.0, 1.0, (mask_size(env.action_space),), np.float32)
        obs_space = env.observation_space
        self._is_dict = isinstance(obs_space, spaces.Dict)
        if self._is_dict:
            if MASK_KEY in obs_space.spaces:
                raise ValueError(f"the observation already has a {MASK_KEY!r} key")
            self.observation_space = spaces.Dict({**obs_space.spaces, MASK_KEY: mask_space})
        else:
            self.observation_space = spaces.Dict({OBS_KEY: obs_space, MASK_KEY: mask_space})

    def action_masks(self) -> np.ndarray:
        if self._mask_fn is not None:
            return np.asarray(self._mask_fn(self.env))
        return np.asarray(self.env.get_wrapper_attr("action_masks")())

    def observation(self, observation: Any) -> dict[str, Any]:
        mask = self.action_masks().astype(np.float32)
        return {**observation, MASK_KEY: mask} if self._is_dict else {OBS_KEY: observation, MASK_KEY: mask}
