# Decision policy at t_d (bk v1): handover

For each flight state at a decision time t_d, the policy returns what to do with the remaining flight:
**continue to B with new mode-0 allocation weights**, or **divert**. The aim is to run it on the cluster at
given time points, fly the recommended action in the simulator, and grade it.

## What it does

Among the thrust pair shares s = (s14, s25, s36), it picks the one with the **least M1 friction at landing**,
subject to:

- **P(fail) ≤ δ:** learned from DB_dev v2 + v3, with a risk model that is convex in the shares.
  Optionally also **P(loss) ≤ δ_loss**.
- **Motor limits:** all motors stay in [200, 840] rad/s at t_d and at landing (white-box trim).
- **Trust region:** s14 ≥ 0.12. Below that, DB_dev has few flights, they fail often and the model is optimistic.
  Without this limit the optimiser goes straight to the motor floor.

If no allocation meets these conditions, the answer is `divert`. The landing site is not chosen yet.

The friction at landing comes from the wear law, d log d1/dt = λ (ω1(d1, s)/ω_ref)², integrated with the trim
from t_d to the planned landing. On the 30 counterfactual families it is within 2 % (no action) and 4 % (4:1)
of the flown branches.

Details and results: `notebooks/bk_05_optimise_allocation.ipynb`.

## Install and run

```bash
pip install -r requirements.txt -r bk/requirements.txt     # torch CPU build is enough
python -m bk.decide bk/examples/cf_states.json --out actions.json            # δ = 0.1
python -m bk.decide state.json --delta 0.1 --delta-loss 0.05 --s14-min 0.12  # all options
python -m bk.decide --example cf_states.json                                  # rebuild the example input
```

- **Input:** a JSON file with one state (an object) or many (a list).
- **Output:** the same structure, as JSON. A state with an error gets `{"id", "error"}` and the batch goes on.
- **Speed:** about 10–15 s per state on one CPU core, nearly all of it white-box trims. States are independent,
  so a batch can be split across jobs.
- **Models:** already trained, in `bk/artifacts/` (made with `python -m bk.train_policy`, about 5 min).
  - The tree models (`*.joblib`) need scikit-learn 1.9.1. With another version they are skipped and only the
    `tree_p_fail` cross-check is missing.
  - The convex models (`*.pt`) load with any torch ≥ 2.6.
  - Trained with Python 3.13.

From MATLAB:

```matlab
fid = fopen('state.json', 'w'); fprintf(fid, '%s', jsonencode(state)); fclose(fid);
system('python -m bk.decide state.json --out action.json');
action = jsondecode(fileread('action.json'));
if strcmp(action.decision, 'continue'), w = action.action.weights_M1_M6; end
```

## Input: the state at t_d

| Field | Unit | Meaning |
|---|---|---|
| `id` | | optional, echoed back |
| `t_d_s` | s | decision time (from take-off of the log) |
| `t_end_planned_s` | s | planned touchdown at B (we use `nominal_duration_s`) |
| `d1_at_t_d` | × healthy | M1 friction factor at t_d (now the simulator truth, later the encoder estimate) |
| `lam_per_s` | 1/s | M1 wear rate λ. Or omit it and give `history` instead |
| `history` | | optional `{"t": [...], "d1": [...], "omega1": [...]}` before t_d; λ is then fitted as in `hexakit.pilot.lambda_from_history` |
| `mass_kg` | kg | current mass |
| `speed_mean_ms`, `speed_max_ms` | m/s | planned cruise speeds of the flight |
| `wind_speed_ms`, `wind_from_deg` | m/s, deg | mean wind |
| `altitude_m`, `route_length_m` | m | flight altitude, route length |
| `lqr_factors` | | the 10 LQR factors (order as in `docs/05_DATA_DICTIONARY.md`) |
| `friction_at_takeoff` | × healthy | optional, default 1 |

Example: `bk/examples/cf_states.json` holds the 30 counterfactual families, with d1 at t_d and λ taken from the
fault design.

## Output

| Field | Meaning |
|---|---|
| `decision` | `continue` or `divert` |
| `action.weights_M1_M6` | **mode-0 weights to switch to at t_d**, normalised to a minimum of 1. Both motors of a pair get the same weight, so 4:1 appears as `[2.5, 1, 1, 2.5, 1, 1]` (same pair shares as `[4, 1, 1, 1, 1, 1]`) |
| `action.shares` | the pair shares (s14, s25, s36) |
| `action.d1_at_landing_pred` | predicted M1 friction factor at landing |
| `action.p_fail`, `action.p_loss` | predicted risk of the action |
| `action.tree_p_fail` | the same risk from gradient-boosted trees. They are a cross-check: if `trees_disagree` is true (trees above δ), the convex model may be wrong there |
| `trust_region_binding` | true if the choice sits on s14 = 0.12, i.e. the trust region decided, not the risk |
| `reference.no_action`, `reference.rule_4to1` | the same figures for no action and for the 4:1 rule, for comparison |

## What to expect, and limits

- On the 30 counterfactual families at δ = 0.1, the result is in `bk/examples/cf_actions_delta0.1.json`:
  - 28 continue and 2 divert. In 27 families the choice is s14 = 0.12 (weights 3.67 : 1).
  - The predicted friction at landing is 11 % below the 4:1 rule and 40 % below no action.
  - The trees disagree in 4 families: S484, S498, S506, S507.
- **The trust region decides almost always.** Where the safe lower limit of s14 lies is the open question, and
  only flights can answer it.
- Only the pair shares are chosen. Speed, LQR gains and payload drop are left as flown, and mode-1 switching in
  flight is not used.
- A divert is not modelled. The output only says that continuing is too risky.
- d1 at t_d and λ are inputs. On board they would come from the encoder and λ̂; in the simulator they can be the
  truth.
- The risk models carry the limits of DB_dev: no flight in it combines mode 0 with sampled LQR gains, and all
  models under-predict the no-action branch of the counterfactual set.

## What would help most

1. **Fly the recommended actions** of `bk/examples/cf_actions_delta0.1.json`: switch at `t_d_s` to
   `weights_M1_M6`, same seeds as the counterfactual branches. This grades the optimiser.
2. **An s14 sweep** on a few families: 0.08, 0.10, 0.12, 0.14 and 1/6, with s25 = s36. This locates the safe
   lower limit and replaces the 0.12 judgement.
3. **Divert flights**, so that the `divert` answer can name a landing site.
