# Gradient flow (`training.gradient_flow`)

One config block decides which parameter groups train and which computations
send them gradient. Every cut is applied at ONE place, inside the model
forward, before any loss function runs.

Code: `causaliT/training/core/gradient_flow.py` (schema, checks),
`OrderFactorizedSelfAttention._cut` (cut point),
`AttentionSelectorForecaster.set_gradient_flow` (install),
`PhaseController._apply_gradient_flow` (per phase).
Tests: `tests/test_gradient_flow.py`.

## 1. Why

The old flags (`detach_order_mask`, `anti_adjacency_detach_c_residuals`,
`order_path_surgery`, `train_struct_gate`, ...) were read by individual loss
functions. A loss path that did not read a flag ignored it silently. Example:
`anti_adjacency_detach_c_residuals` had no effect under
`aggregate_minibatches: true`, so in the v4 run the residual path stayed live
although the config said it was cut.

Now the loss functions never see a flag. They receive tensors that are
already cut, so the standard, minibatch-aggregated and unrolled (DARTS) paths
all obey the same config.

## 2. Terms (PyTorch naming)

| Term | Meaning |
|---|---|
| `fixed` | The group is never trainable in the run (`requires_grad_(False)`). Global. |
| `detach` | The group still trains, but gets no gradient from the named computation(s): its tensor is `.detach()`-ed where that computation reads it. |
| `all` | Special `detach` value: the group is left out of the phase (not trainable in it). |
| `path_combine` | How the two `order_scores` path gradients are combined. A rule, not a cut. |

## 3. Schema

```yaml
training:
  gradient_flow:
    fixed: []                     # groups never trainable
    detach:                       # group -> computations (or all)
      order_scores: [exclusion]
      struct_gate: [exclusion]
    path_combine: "off"           # off | protect_weight | and

adaptive_training:
  structure:                      # also: joint. Not allowed in other phases.
    gradient_flow:                # REPLACES training-level detach/path_combine
      detach:
        order_scores: [exclusion]
        struct_gate: all
      path_combine: and
```

Rules:

- Omitting `training.gradient_flow` gives the default above (descendant
  exclusion detached, plain sum).
- Writing `detach` REPLACES the default map. To keep the exclusion detached,
  list it explicitly.
- A phase block replaces `detach` and/or `path_combine` of the training
  level; there is no merge. A key the phase omits keeps the training value.
- `fixed` is global; a phase block with `fixed` is an error.
- Only `joint` and `structure` accept a block. Reconstruction phases never
  train the structure.
- A group may not be both fixed and detached.
- Bare `off` is read by YAML as `false`; it is accepted as `off`.

## 4. Groups

| Group | Parameters (name substring) | Accepts |
|---|---|---|
| `order_scores` | `order_scores`, `order_log_tau`, `order_tau_rho` | per-computation cuts, `all`, `fixed` |
| `struct_gate` | `struct_gate_logits` (G_S) | per-computation cuts, `all`, `fixed` |
| `query_embed` | `query_embed` (G_R free query tables) | `all`, `fixed` |
| `query_projection` | `query_projection` (structural W_q) | `all`, `fixed` |
| `key_projection` | `key_projection` (structural W_K) | `all`, `fixed` |
| `structural` | every structural-routing parameter | `all`, `fixed` |
| `reconstruction` | every reconstruction-routing parameter | `all`, `fixed` |

## 5. Computations (cut points)

| Computation | What it reads | Groups |
|---|---|---|
| `structural_forward` | applied edge E (M, pi_S) of the structural forward, hence the residuals: the RESIDUAL path of the order loss (unrolled passes inherit it) | `order_scores`, `struct_gate` |
| `order_loss.weight` | order mask M used directly in the order loss: the WEIGHT path | `order_scores` |
| `exclusion` | attached descendant exclusion (soft closure of pi * M) | `order_scores`, `struct_gate` |
| `l0` | pi_S in the L0 penalty | `struct_gate` |

Built-in cuts (always on, not configurable):

- G_R is detached in every structure forward.
- The order-loss pair weights are detached, so G_S reaches the order loss
  only through `structural_forward`.

The cuts act on the order-factorized selector
(`OrderFactorizedSelfAttention`). With other attention types only `fixed` and
`all` have an effect.

## 6. Path combination

`order_scores` receives two gradients: `g_w` (weight path) and `g_r`
(residual path). Both must be live for a rule other than `off`.

| Rule | Update |
|---|---|
| `off` | `g_w + g_r` |
| `protect_weight` | `g_w + g_r'`, where `g_r'` is `g_r` minus its projection opposing `g_w` |
| `and` | `g_w + g_r` on entries where both signs agree, 0 elsewhere |

Constraints (checked at install):

- `protect_weight` / `and` need separate structural forwards and neither
  `order_loss.weight` nor `structural_forward` detached for `order_scores`.
- `training.order_loss.anticausal` requires `path_combine: protect_weight`,
  stated explicitly.
- `aggregate_minibatches` with `anti_adjacency_test: joint` requires
  `order_scores: [order_loss.weight]` detached.

## 7. Trainable set per phase (adaptive trainer)

```
trainable(phase) = phase type
                   - training.gradient_flow.fixed
                   - groups with detach: all in this phase
```

Phase type: structure params in `structure` / `joint`; reconstruction params
in `warmup` / `reconstruct` / `final_reconstruct` / `joint`.

## 8. Checks

All are hard errors.

1. **Legacy keys** (at forecaster / controller construction): every removed
   key raises and names its replacement (section 9).
2. **Schema**: unknown groups, computations or keys, or a computation that
   does not read the group.
3. **Reachability** (static, at startup, for every structure/joint phase of
   the schedule): a trainable cuttable group whose every gradient source is
   detached or inactive (order loss off, `lambda_l0 = 0`, exclusion not
   consumed) raises with a per-computation report.
4. **Dead gradient** (runtime): a trainable group whose gradient, over the
   entries the model reads, is exactly 0 (or None) for 5 consecutive
   structural steps raises. Weak or saturated gradients never trigger it.
   For G_S only the strict upper triangle is read.

The installed flow is logged at each structure/joint phase entry
(`[adaptive] gradient flow '<phase>': ...`), together with the metrics
`struct_gate_trainable` and `order_path_combine_and`.

## 9. Migration from removed keys

| Removed key | Replacement |
|---|---|
| `training.detach_order_mask: true` | `detach: {order_scores: [order_loss.weight]}` |
| `training.anti_adjacency_detach_c_residuals: true` | `detach: {order_scores: [structural_forward], struct_gate: [structural_forward]}` |
| `training.order_path_surgery: X` | `path_combine: X` |
| `training.freeze_structural_params: true` | `fixed: [structural]` |
| `training.freeze_reconstruction_params: true` | `fixed: [reconstruction]` |
| `model.kwargs.order_detach_exclusion: false` | omit `exclusion` from the `detach` lists |
| `freeze_query_projection: true` | `fixed: [query_projection]` |
| `freeze_key_projection: true` | `fixed: [key_projection]` |
| `adaptive_training.<phase>.train_struct_gate: false` | `<phase>.gradient_flow.detach: {struct_gate: all}` |
| `adaptive_training.<phase>.weight_path: false` | `<phase>.gradient_flow.detach: {order_scores: [order_loss.weight]}` |
| `adaptive_training.<phase>.path_surgery: X` | `<phase>.gradient_flow.path_combine: X` |

When a `detach` map is written, re-add the default `exclusion` entries if
they are still wanted (section 3). Example: `detach_order_mask: true` with
the default exclusion becomes

```yaml
gradient_flow:
  detach:
    order_scores: [order_loss.weight, exclusion]
    struct_gate: [exclusion]
```

## 10. Recipes

G_S left out of the structure phase, order trained by both paths with sign
AND:

```yaml
adaptive_training:
  structure:
    gradient_flow:
      detach:
        order_scores: [exclusion]
        struct_gate: all
      path_combine: and
```

Order trained by the residual path only:

```yaml
training:
  gradient_flow:
    detach:
      order_scores: [order_loss.weight, exclusion]
      struct_gate: [exclusion]
```

Freeze the structural projections for the whole run:

```yaml
training:
  gradient_flow:
    fixed: [query_projection, key_projection]
```

