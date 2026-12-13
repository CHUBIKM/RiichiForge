# RiichiForge vector API v1

[English overview](../README.md) · [中文首页](../README.zh-CN.md) · [Runnable example](../examples/vector_env.py)

Use the same four-player decision loop on CPU and CUDA. CPU outputs are NumPy arrays. CUDA outputs are PyTorch tensors on the selected GPU. Importing `riichiforge` on CPU requires only the native extension and NumPy. The interface uses a five-value step result with four seats per table. It is a multi-agent API with no Gymnasium dependency.

```python
import riichiforge as rf

with rf.make("red_4p", device="cpu", num_envs=32, round_mode="half",
             reward="score", auto_reset=True) as env:
    obs, info = env.reset(seed=42)
    for _ in range(128):
        mask = info["legal_action_mask"]
        ids = mask.argmax(1)      # first legal global ID on NumPy
        obs, reward, terminated, truncated, info = env.step(ids)
```

Use `device="cuda"` or `"cuda:0"` on NVIDIA systems and `mask.long().argmax(1)` for a PyTorch boolean mask. The [example](../examples/vector_env.py) uses random legal choices on both devices. An environment belongs to a single thread and CUDA stream.

## Configuration and input

| Argument | Contract |
|---|---|
| `rules` | `red_4p` (default) aliases `mahjax_red_4p`. The other profile is `mahjong_soul`. Both use the explicit 87-ID controller here. The low-level CPU game still offers native candidates. Three-player games use the existing native interface. |
| `round_mode` | `single` ends after one hand, `east` schedules East, `half` schedules East and South. A bust may end early. Dealer repeats and extra rounds can extend a match. Single-hand settlement awards leftover sticks using the local match tie-break. Only red-fives half games have cross-engine replay coverage. |
| `num_envs` | 1 to 65,536 tables. Every call supplies one action per table, including inactive rows. |
| `reward` | `score` (default) gives point changes divided by 100 in absolute seat order. The riichi pot can temporarily hold points. `rank` gives zero until completion and then 1, 1/3, −1/3 or −1. |
| `auto_reset` | Defaults to false. If true, completed and truncated rows restart in the same call. New observations and masks are returned alongside the outgoing rewards and results. |
| `max_steps` | Optional positive limit in explicit prompts per episode. Natural completion wins on the boundary. A limit truncates, without settlement or rank reward. |
| `workers` | CPU thread count, default 1. OpenMP is optional. CUDA uses one thread per table. |

`reset(seed=None, *, mask=None, deck=None, dealer=None)` returns `(obs, info)`. Pass an unsigned 64-bit Python seed to restart the selected streams. Omitting it advances the selected streams by one episode. The constructor starts at seed zero. A boolean mask of shape `[N]` leaves other seats and tables untouched. The table RNG index is `table + episode * N`, so early termination in another row cannot change a table's deal. The default dealer rotates as `(table + episode) % 4`.

For reproducible deals, pass `deck` as int8 `[N, 136]` in MahJax order and optionally `dealer` as int32 `[N]` in 0–3. The deck applies only to the initial hand. All rows must have four copies of each kind including one red five per suit. Explicit input validation may synchronize CUDA. Ordinary actions, auto-reset and device snapshots stay on the selected device.

## Observations

`observe()` returns the same structure as reset without advancing. Public arrays are independent of later steps. Seats in the top-level arrays are absolute. Tile types 0–26 are the three suits, 27–33 honors. Red fives use 34–36 in the 37-kind hand and are merged with normal fives in 34-kind counts.

| Field | Dtype and shape | Meaning |
|---|---|---|
| `obs["hand"]` | int32 [N,37] | Acting seat's concealed tiles, split by red identity |
| `obs["visible"]` | int32 [N,34] | Visible counts using the native observation convention |
| `obs["scores"]` | int32 [N,4] | Raw points in the state now shown |
| `obs["current_player"]` | int32 [N] | Responding or acting seat, −1 on frozen rows |
| `obs["last_draw"]` | int32 [N] | The acting seat's own drawn tile or −1 |
| `obs["frame"]` | int32 [N,96] | Packed public frame for advanced use. Sampling uniforms and job IDs are removed. Prefer the named fields for new code. |
| `info["legal_action_mask"]` | bool [N,87] | Legality for the returned observation. All false on frozen rows. |

`policy_inputs()` returns float32 `observation [N,64,34]`, `context [N,16]`, `candidates [N,32,47]`, boolean `mask [N,32]` and int64 `action_ids [N,32]`. Slots are ordered by ID and padded with −1. Map the chosen slot through `action_ids` before calling `step`. Candidate feature 46 marks a red tile, including one taken from hand for a call. In the four-player staged protocol feature 5 marks tsumogiri and context 7 indicates the second stage of riichi.

`observe_privileged()` separately returns `hands [N,4,37]` and `live_counts [N,34]` in int32 for critic training and diagnostics. Keep these values and snapshots away from deployed actors.

## Actions and time boundaries

Call `step(actions)` with int64 `[N]` global IDs. Each call accepts one explicit prompt. The environment does not automatically take wins or skip sole options. This differs from the optimized PPO collector.

| ID | Action |
|---|---|
| 0–36 | Discard from hand |
| 37–70 | Closed or added kan, indexed by tile type |
| 71, 72, 73, 74 | Tsumogiri, riichi declaration, tsumo, ron |
| 75, 76, 77 | Pon, red pon, open kan |
| 78–83 | Chi by position of the called tile, each paired with a red variant |
| 84, 85, 86 | Pass, nine terminals or abort confirmation, reserved dummy |

Only choose marked actions. Red call variants depend on the ruleset. A riichi declaration is followed by a discard prompt. Higher-priority claims resolve before lower claims are offered. The manual transition ID 86 is never legal.

`step` returns the next observation, float32 `reward [N,4]`, boolean `terminated [N]`, boolean `truncated [N]` and `info`. Step metadata belongs to the transition that just ran except for the next mask.

- `info["scores"]` and `info["ranks"]` are the outgoing raw points and zero-based ranks in absolute seat order. Unsettled ranks are −1. Read these arrays for a completed episode even when auto-reset is on.
- `steps` counts accepted prompts and `hands` counts finished hands. `valid` identifies an accepted action. `error` is 0 on success, 7 for illegal actions, 13 for the configured time limit. Other nonzero codes signal engine errors. Reject those runs.
- Malformed input shapes or dtypes raise before advancing. Illegal IDs truncate just that row. A frozen row ignores actions, preserves its terminal flags and gives zero subsequent rewards. Count a new terminal event with `terminated & info["valid"]`.
- A truncation is not a completed match. This API does not synthesize a bootstrap observation at the time limit. For full-hanchan PPO, leave `max_steps` unset and reject incomplete samples.

## Branching and deployment

`handle = env.snapshot()` captures all tables and their deal streams. `env.restore(handle)` returns observations and masks. Handles are private to that instance and reusable until released or the environment closes. Save any external sampler RNG separately. Use the context manager or call `close()`.

Public actor format 2 records the rule profile, number of seats, episode mode, action and feature versions, automatic response conventions and base reward. `load_public_policy(path, expected_rules="mahjax_red_4p")` rejects incompatible metadata. The evaluation CLI follows the stored protocol. Format 1 lacks a profile and defaults to Mahjong Soul with a warning. Recover historical MahJax actors by re-exporting the original device checkpoint. The training checkpoint format remains unchanged.
