# Policy rollout videos

Deterministic rollouts of the locked dual-agent reference checkpoint
[`assets/dual_agent_checkpoints/model_3200_locked_reference.pt`](../../assets/dual_agent_checkpoints/model_3200_locked_reference.pt),
rendered headlessly with [`eval/render_force_reactive.py`](../../eval/render_force_reactive.py)
on a single RTX 4090.

Each clip ships with the sidecar `.json` the renderer wrote alongside it, so every
number quoted below is reproducible from the artifact rather than transcribed by hand.

## What the overlays mean

| marker | meaning |
|---|---|
| green sphere | commanded hand target — the *command interface* this project is about (a hand pose relative to the torso) |
| red sphere | that hand's actual grasp site |
| yellow line | the tracking error the two bracket |
| cyan arrow | the external wrench physics actually delivered to the wrist, read back out of `xfrc_applied` (not what the force field *asked* for), at 0.016 m/N |

Two views per frame: front-quarter and side. The camera tracks the pelvis, because the
robot walks — a fixed camera loses a walking policy in about two seconds.

The env rendered is the **median** peak-tilt env among those that survived the whole
clip, out of 48. Never the best one: picking the prettiest env out of 48 is how you end
up believing a policy is better than it is.

## Clips

### 1. Carry regime, walking — `carry_walk`

![carry regime walking](carry_walk.gif)

[full quality mp4](carry_walk.mp4) · [metrics](carry_walk.json)

Sustained, mostly-vertical hand load while tracking a forward velocity command. The
disturbance curriculum is pinned at **scale 0.275**, the value `model_3200`'s own sidecar
records as its validated scale, so the wrench in the video is the wrench the checkpoint was
actually evaluated under.

`cmd vx 0.30 m/s` → `measured 0.15 m/s` · applied wrench peak **14.6 N** ·
survival **1.00** (0/48 fell) · median peak tilt 10.8° (worst env 16.3°) ·
mean hand error 16.8 cm (L) / 15.3 cm (R)

### 2. Push regime, harder — `push_hard`

![push regime](push_hard.gif)

[full quality mp4](push_hard.mp4) · [metrics](push_hard.json)

The other regime: horizontal resistance correlated with commanded forward velocity — the
robot *applying* a force rather than resisting one. Push resistance scales roughly as
`15 × vx × curriculum_scale`, so at the validated 0.275 it is only ~2 N and invisible;
this clip runs `vx 0.6` at **scale 1.0** to put it on screen. That is deliberately
*beyond* the checkpoint's validated scale, and is labelled as such.

`cmd vx 0.60 m/s` → `measured 0.34 m/s` · applied wrench peak **10.9 N** ·
survival **1.00** (0/48 fell) · median peak tilt 10.4° (worst env 14.8°) ·
mean hand error 18.7 cm (L) / 16.8 cm (R)

Velocity tracking degrades markedly here — 0.34 m/s against a commanded 0.60 — which is the expected cost of
running past the validated force scale, and is the reason that scale is quoted on every clip.

### 3. Zero velocity command — `stand_zerovel`

![zero velocity command gait pathology](stand_zerovel.gif)

[full quality mp4](stand_zerovel.mp4) · [metrics](stand_zerovel.json)

**A negative result, kept because it is one.** The velocity command here is exactly zero.
The policy stands quietly and then breaks into a stepping/bouncing gait anyway — visible
from roughly 4 s onward. This is the pathology the reward-budget analysis in
[`../RESULTS.md`](../RESULTS.md) explains: the `foot_gait` term alone outweighs every
uprightness term combined by 4.1×.

`cmd vx 0.00 m/s` → `measured -0.01 m/s` · survival **0.96** (2 of 48 envs fell) ·
median peak tilt 7.4° — but **worst env 64.0°**, i.e. a topple, under no command at all. That spread is exactly
why the metrics json reports worst as well as median: the median env here looks fine.

## Regenerating these

```bash
python eval/render_force_reactive.py \
    --checkpoint assets/dual_agent_checkpoints/model_3200_locked_reference.pt \
    --regime carry --vx 0.3 --force-scale 0.275 --steps 500 --num-envs 48 \
    --out docs/videos/carry_walk.mp4

python eval/render_force_reactive.py --regime push --vx 0.6 --force-scale 1.0 ...
python eval/render_force_reactive.py --regime carry --vx 0.0 --force-scale 0.275 ...
```

Rendering requires a **CUDA GPU** — mjlab simulates through MuJoCo-Warp and will not run
on a CPU-only machine.

Two gotchas the renderer documents inline, both of which silently produce wrong videos:

- The disturbance curriculum defaults to `gate_mode="falls"` starting at `scale=0.0`. Left
  alone it applies **0.0 N**, i.e. a "force-reactive" clip with no force in it.
- Assigning `regime` after `reset()` does nothing to the force magnitudes, which are drawn
  from `carry_prob` at the first sample. Getting this wrong produces carry and push clips
  with byte-identical force peaks.

## Interactive alternative

[`play_dual_agent.py`](../../play_dual_agent.py) drives the same checkpoints through a
Viser browser GUI with live velocity / hand-pose / per-hand force sliders. That is the
right tool at a desk; this directory is what a pipeline can produce without a human.
