import gymnasium as gym
import numpy as np
from gymnasium import spaces


class RandomMaskEnv(gym.Env):
    """Random observations and a random legal set each step; counts the illegal actions it receives.

    Episodes last 3 to 12 steps, so episode starts fall inside the recurrent buffer's sequences.
    """

    def __init__(self, action_space: spaces.Space | None = None, dict_obs: bool = False) -> None:
        self.action_space = action_space or spaces.Discrete(6)
        self.dims = (
            [int(self.action_space.n)] if isinstance(self.action_space, spaces.Discrete) else list(self.action_space.nvec)
        )
        box = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.observation_space = spaces.Dict({"a": box, "b": box}) if dict_obs else box
        self.illegal = 0
        self.steps = 0

    def _draw(self):
        parts = []
        for n in self.dims:
            legal = self.np_random.random(n) < 0.4
            legal[self.np_random.integers(n)] = True
            parts.append(legal)
        self._mask = np.concatenate(parts)
        draws = [self.np_random.uniform(-1, 1, 4).astype(np.float32) for _ in range(2)]
        return {"a": draws[0], "b": draws[1]} if isinstance(self.observation_space, spaces.Dict) else draws[0]

    def action_masks(self) -> np.ndarray:
        return self._mask

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._left = int(self.np_random.integers(3, 13))
        return self._draw(), {}

    def step(self, action):
        chosen = np.atleast_1d(action)
        offsets = np.cumsum([0, *self.dims[:-1]])
        self.illegal += int(not self._mask[offsets + chosen].all())
        self.steps += 1
        self._left -= 1
        return self._draw(), float(chosen[0] == 0), self._left == 0, False, {}


class CueEnv(gym.Env):
    """Shows one of ``k`` cues, waits ``delay`` blank steps, then asks for the cue.

    Only the wait action, ``k``, is legal before the question, and only the ``k`` answers at it,
    so a masked random policy answers right 1 time in ``k``, and so does one without memory.
    """

    def __init__(self, k: int = 2, delay: int = 2) -> None:
        self.k, self.delay = k, delay
        self.action_space = spaces.Discrete(k + 1)
        self.observation_space = spaces.Box(0.0, 1.0, (k + 1,), np.float32)

    def _obs(self) -> np.ndarray:
        obs = np.zeros(self.k + 1, np.float32)
        if self.t == 0:
            obs[self.cue] = 1.0
        if self.t == self.delay + 1:
            obs[self.k] = 1.0
        return obs

    def action_masks(self) -> np.ndarray:
        asking = self.t == self.delay + 1
        return np.array([asking] * self.k + [not asking])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t, self.cue = 0, int(self.np_random.integers(self.k))
        return self._obs(), {}

    def step(self, action):
        if self.t == self.delay + 1:
            return self._obs(), float(action == self.cue), True, False, {}
        self.t += 1
        return self._obs(), 0.0, False, False, {}
