import numpy as np
import pytest
import torch as th
from envs import CueEnv, RandomMaskEnv
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.policies import RecurrentMultiInputActorCriticPolicy
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from maskable_lstm_ppo import ActionMaskObservation, MaskableLstmPolicy, MaskableRecurrentPPO

ENVS = {
    "discrete": {},
    "multidiscrete": {"action_space": spaces.MultiDiscrete([3, 4])},
    "dict-obs": {"dict_obs": True},
}


def make_venv(n_envs=4, env_class=RandomMaskEnv, **kwargs):
    return DummyVecEnv([lambda: ActionMaskObservation(env_class(**kwargs)) for _ in range(n_envs)])


def make_model(venv, **kwargs):
    kwargs = {"n_steps": 32, "batch_size": 64, "n_epochs": 2, "seed": 0, **kwargs}
    return MaskableRecurrentPPO("MultiInputLstmPolicy", venv, **kwargs)


def play(model, venv, steps=200, deterministic=False):
    obs, state, starts = venv.reset(), None, np.ones(venv.num_envs, dtype=bool)
    for _ in range(steps):
        actions, state = model.predict(obs, state=state, episode_start=starts, deterministic=deterministic)
        obs, _, starts, _ = venv.step(actions)
    return sum(venv.get_attr("illegal"))


@pytest.mark.parametrize("env", ENVS)
def test_training_never_takes_a_masked_action(env):
    venv = make_venv(**ENVS[env])
    make_model(venv).learn(256)
    assert sum(venv.get_attr("steps")) >= 256
    assert sum(venv.get_attr("illegal")) == 0


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("env", ENVS)
def test_predict_never_returns_a_masked_action(env, deterministic):
    venv = make_venv(**ENVS[env])
    assert play(make_model(venv), venv, deterministic=deterministic) == 0


class ReplayLogProbs(BaseCallback):
    """Re-evaluates the rollout before each update, as the update first does."""

    def __init__(self):
        super().__init__()
        self.gaps = []

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        with th.no_grad():
            for data in self.model.rollout_buffer.get(batch_size=64):
                actions = data.actions
                if isinstance(self.model.action_space, spaces.Discrete):
                    actions = actions.long().flatten()
                _, log_prob, _ = self.model.policy.evaluate_actions(
                    data.observations, actions, data.lstm_states, data.episode_starts
                )
                self.gaps.append((log_prob - data.old_log_prob)[data.mask > 1e-8].abs().max().item())


@pytest.mark.parametrize("env", ENVS)
def test_update_replays_the_rollout_log_probs(env):
    replay = ReplayLogProbs()
    make_model(make_venv(**ENVS[env])).learn(256, callback=replay)
    assert replay.gaps and max(replay.gaps) < 1e-5


def test_save_and_load(tmp_path):
    venv = make_venv(n_envs=2)
    model = make_model(venv)
    model.learn(128)
    model.save(tmp_path / "model")
    loaded = MaskableRecurrentPPO.load(tmp_path / "model", env=venv)
    assert isinstance(loaded.policy, MaskableLstmPolicy)
    obs, state, starts = venv.reset(), None, np.ones(2, dtype=bool)
    for _ in range(20):
        actions, new_state = model.predict(obs, state=state, episode_start=starts, deterministic=True)
        loaded_actions, _ = loaded.predict(obs, state=state, episode_start=starts, deterministic=True)
        np.testing.assert_array_equal(actions, loaded_actions)
        obs, _, starts, _ = venv.step(actions)
        state = new_state


def test_learns_a_memory_task():
    venv = make_venv(n_envs=8, env_class=CueEnv)
    model = make_model(venv, n_steps=64, batch_size=128, n_epochs=4, learning_rate=3e-3)
    model.learn(20_000)
    obs, state, starts = venv.reset(), None, np.ones(8, dtype=bool)
    answers = []
    while len(answers) < 400:
        actions, state = model.predict(obs, state=state, episode_start=starts, deterministic=True)
        obs, rewards, starts, _ = venv.step(actions)
        answers.extend(rewards[starts])
    assert np.mean(answers) > 0.9  # masked random, and any policy without memory, answer 0.5


def test_stock_recurrent_ppo_ignores_action_masks():
    """The trap: ``ActionMasker`` gives ``RecurrentPPO`` a mask, which it never reads."""
    venv = DummyVecEnv([lambda: ActionMasker(RandomMaskEnv(), lambda env: env.action_masks()) for _ in range(4)])
    assert play(RecurrentPPO("MlpLstmPolicy", venv, n_steps=32, seed=0), venv) > 0


def test_refuses_what_would_ignore_the_mask():
    with pytest.raises(TypeError, match="MaskableLstmPolicy"):
        MaskableRecurrentPPO(RecurrentMultiInputActorCriticPolicy, make_venv())
    with pytest.raises(ValueError, match="ActionMaskObservation"):
        MaskableRecurrentPPO("MultiInputLstmPolicy", DummyVecEnv([lambda: RandomMaskEnv(dict_obs=True)]))


def test_wrapper_adds_the_mask():
    box = ActionMaskObservation(RandomMaskEnv())
    assert set(box.observation_space.spaces) == {"observation", "action_mask"}
    obs, _ = box.reset(seed=0)
    np.testing.assert_array_equal(obs["action_mask"], box.action_masks())
    assert box.observation_space.contains(obs)
    fixed = ActionMaskObservation(RandomMaskEnv(), mask_fn=lambda env: np.arange(6) < 2)
    obs, _ = fixed.reset(seed=0)
    np.testing.assert_array_equal(obs["action_mask"], [1, 1, 0, 0, 0, 0])
    nested = ActionMaskObservation(RandomMaskEnv(spaces.MultiDiscrete([3, 4]), dict_obs=True))
    assert set(nested.observation_space.spaces) == {"a", "b", "action_mask"}
    assert nested.observation_space["action_mask"].shape == (7,)
    multibinary = RandomMaskEnv()
    multibinary.action_space = spaces.MultiBinary(3)
    with pytest.raises(NotImplementedError):
        ActionMaskObservation(multibinary)
