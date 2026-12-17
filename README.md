# maskable-lstm-ppo

Action masking for [sb3-contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)'s
`RecurrentPPO`.

sb3-contrib has `MaskablePPO`, which masks actions but has no memory, and `RecurrentPPO`, which has an
LSTM but no masking. This package combines them: `MaskableRecurrentPPO` is `RecurrentPPO` whose policy
never takes an action the environment masks, in rollouts or in `predict`.

It is an independent project, not part of SB3 or sb3-contrib.

> **Note:** stock `RecurrentPPO` never reads `action_masks()`. Wrapping an env in `ActionMasker` and
> training `RecurrentPPO` on it trains an unmasked policy, with no error or warning.

## Install

```bash
pip install maskable-lstm-ppo
```

It needs `sb3-contrib>=2.8,<3`. CI tests sb3-contrib 2.8.0 and 2.9.2, and runs weekly against the main
branches of SB3 and sb3-contrib.

## Usage

The env gives its mask as for `MaskablePPO`, through an `action_masks()` method or a `mask_fn`. Wrap it
in `ActionMaskObservation`, which puts the mask into the observation:

```python
from maskable_lstm_ppo import ActionMaskObservation, MaskableRecurrentPPO

env = ActionMaskObservation(env)  # or ActionMaskObservation(env, mask_fn)
model = MaskableRecurrentPPO("MultiInputLstmPolicy", env).learn(100_000)

obs, _ = env.reset()
action, state = model.predict(obs, episode_start=[True])
```

`predict` takes no `action_masks` argument: the mask is part of the observation.

## Supported

- Actions: `Discrete` and `MultiDiscrete`. A `MultiDiscrete` mask is the masks of its sub-actions,
  concatenated, as in `MaskablePPO`.
- Observations: `Dict` gains an `"action_mask"` key; any other space, such as `Box`, becomes
  `{"observation": obs, "action_mask": mask}`.
- Everything else is `RecurrentPPO`'s: its arguments, `save` and `load`, its buffer and its loss.

## How it works

`RecurrentPPO`'s buffer cuts each rollout into padded sequences. A mask has to be stored and padded with
them, or each update computes its probability ratio under the wrong set of legal actions. Here the mask
is an observation key, so the stock `RecurrentDictRolloutBuffer` stores and pads it with the other keys,
and the policy applies it where it builds the action distribution, with sb3-contrib's own masked
distributions. Padded steps have an all-zero mask, which gives a finite uniform distribution, and
`RecurrentPPO` leaves them out of the loss.

The tests check that no masked action is taken in training or in `predict`, that each update replays the
log-probabilities of the rollout (to 1e-5), that a saved model loads and acts the same, and that it learns
a task masked random cannot: remember a cue across steps where only waiting is legal.

## Caveats

- The mask is also an input of the features extractor, as any observation key is.
- With `VecNormalize`, leave the mask out of normalization: `norm_obs_keys` with every other key.
- `MultiBinary` actions are not supported yet: sb3-contrib's masked Bernoulli distribution needs an action
  layer twice as wide as `RecurrentPPO` builds.

## Related projects

Two other packages combine masking with recurrent PPO on top of sb3-contrib, both installed from a clone
([maskable-recurrent-ppo](https://github.com/3067997259-design/maskable-recurrent-ppo/blob/57c861c4135f5d3a3439faa2016347b43db0c668/README.md#L25), [sb3x-extensions](https://github.com/jiecovic/sb3x-extensions/blob/d600c0dffee5838e9dbe660538c5197156e12975/README.md#L39-L50)). Links are to the
commits compared.

| | [maskable-recurrent-ppo](https://github.com/3067997259-design/maskable-recurrent-ppo) | [sb3x-extensions](https://github.com/jiecovic/sb3x-extensions) (`MaskableHybridRecurrentPPO`) | this package |
|---|---|---|---|
| Actions | [`Discrete`, `MultiDiscrete`](https://github.com/3067997259-design/maskable-recurrent-ppo/blob/57c861c4135f5d3a3439faa2016347b43db0c668/README.md#L80-L82) | [a `Dict` of a `Box` and a `MultiDiscrete`](https://github.com/jiecovic/sb3x-extensions/blob/d600c0dffee5838e9dbe660538c5197156e12975/README.md#L78-L97), so mixed continuous and discrete actions too | `Discrete`, `MultiDiscrete` |
| Observations | [not `Dict`](https://github.com/3067997259-design/maskable-recurrent-ppo/blob/57c861c4135f5d3a3439faa2016347b43db0c668/README.md#L80-L82) | [`Box`](https://github.com/jiecovic/sb3x-extensions/blob/d600c0dffee5838e9dbe660538c5197156e12975/src/sb3x/common/maskable/recurrent_buffers.py#L29), [`Dict`](https://github.com/jiecovic/sb3x-extensions/blob/d600c0dffee5838e9dbe660538c5197156e12975/src/sb3x/common/maskable/recurrent_buffers.py#L208) | `Box`, `Dict` |
| Where the mask is stored | [its own rollout buffer](https://github.com/3067997259-design/maskable-recurrent-ppo/blob/57c861c4135f5d3a3439faa2016347b43db0c668/src/maskable_recurrent_ppo/buffers.py#L71) | [its own rollout buffer](https://github.com/jiecovic/sb3x-extensions/blob/d600c0dffee5838e9dbe660538c5197156e12975/src/sb3x/common/maskable/recurrent_buffers.py#L29) | an observation key, in the stock buffer |
| Mask given to `predict` | [`action_masks=` argument](https://github.com/3067997259-design/maskable-recurrent-ppo/blob/57c861c4135f5d3a3439faa2016347b43db0c668/src/maskable_recurrent_ppo/ppo.py#L409) | [`action_masks=` argument](https://github.com/jiecovic/sb3x-extensions/blob/d600c0dffee5838e9dbe660538c5197156e12975/src/sb3x/ppo_mask_hybrid_recurrent/ppo_mask_hybrid_recurrent.py#L570) | in the observation |
| Tests and CI | [tests](https://github.com/3067997259-design/maskable-recurrent-ppo/blob/57c861c4135f5d3a3439faa2016347b43db0c668/README.md#L84-L93), including equivalence with `RecurrentPPO` under all-legal masks and a memory benchmark; [CI on Linux and Windows](https://github.com/3067997259-design/maskable-recurrent-ppo/blob/57c861c4135f5d3a3439faa2016347b43db0c668/.github/workflows/ci.yml#L11-L20) | [tests](https://github.com/jiecovic/sb3x-extensions/tree/d600c0dffee5838e9dbe660538c5197156e12975/tests) | tests; CI on two sb3-contrib releases and weekly on main |
| Extras | [a faster LSTM path](https://github.com/3067997259-design/maskable-recurrent-ppo/blob/57c861c4135f5d3a3439faa2016347b43db0c668/README.md#L75-L79) | [other SB3 variants](https://github.com/jiecovic/sb3x-extensions/blob/d600c0dffee5838e9dbe660538c5197156e12975/README.md#L13-L20) | |

## Roadmap

- 0.2: `MultiBinary` masks; a switch that resets the LSTM state each step, to check whether a task needs
  memory; an example on a [POPGym](https://github.com/proroklab/popgym) task.
- 0.3: an option to keep the mask out of the features extractor; a benchmark against `MaskablePPO` with
  and without stacked frames on memory tasks; ONNX export of one policy step,
  `(obs, mask, h, c, episode_start) -> (action, h', c')`, checked against `predict`, with a page on
  compiling it to C with onnx2c or to `no_std` Rust with burn-onnx, and its size against a
  microcontroller's flash.

## License

MIT
