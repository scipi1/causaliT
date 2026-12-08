# Structural feature optimization

Learn dependence-sensitive kernel scales during reconstruction, then freeze them
during structure optimization. This does not guarantee a U-shaped landscape,
calibrated p-values, or faster causal recovery. The default `fixed` backend
preserves existing RFF and bandwidth behavior.

## Configuration fragment

```yaml
training:
  use_gradient_routing: true
  hsic_cross_fit: true
  aggregate_minibatches: true
  hsic_freeze_bandwidth: false
  order_loss:
    enabled: true
    anticausal: false
  anti_adjacency_nd: hard
  anti_adjacency_null: per_pair
  anti_adjacency_test: pairwise
  hsic_aggregation_opts:
    rff_dim_per_scale: 32
    bandwidth_multipliers: [0.25, 0.5, 1.0, 2.0, 4.0]
    seed: 0
  structural_features:
    backend: adaptive_rff
    learn_bandwidths: true
    learn_scale_weights: true
    bandwidth_factor_bounds: [0.5, 2.0]
    baseline_weight: 0.1
  gradient_flow:
    detach:
      structural_features: [structural_loss]

adaptive_training:
  start_phase: reconstruct
  reconstruct:
    optimize_structural_features:
      active: true
      objective: power
      optimizer: adam
      lr: 0.001
      weight_decay: 0.0
      every_n_epochs: 1
      steps_per_fit: 5
      max_samples: 2048
      variance_floor: 0.000001
      regularization: 0.001
      grad_clip_norm: 1.0
      pair_support: current_order
      seed: 0
  structure:
    gradient_flow:
      detach:
        structural_features: all
```

Retain existing detach entries: phase maps REPLACE the training-level map.
Existing aggregated-HSIC compatibility checks still apply. Warmup and
final_reconstruct do not inherit activation; opt in explicitly in those blocks.
Joint phases can consume fitted features, but cannot optimize them. Structure
and joint require an earlier fit or a fitted checkpoint; allow enough initial
reconstruction epochs to reach the fitting interval.

## Fixed versus detached

- `training.gradient_flow.fixed: [structural_features]`: globally nontrainable.
  Conflicts with active fitting; do not also specify a detach.
- `structural_features: [structural_loss]`: block feature gradients from the
  structural loss, but allow the separate feature-power update.
- `structural_features: all`: no feature updates throughout that phase.
- `structural_features: [feature_power]`: conflicts with active fitting.
- `active: false`: skip fitting without resetting learned parameters.

Features belong to a third optimizer, not reconstruction or structure. They are
frozen outside isolated fitting. Detaching parameters does NOT detach outputs:
first/second derivatives through residual inputs still reach structure and
unrolled refits. V1 requires an explicit structural-loss cut (or global fixed)
for structure/joint and never minimizes HSIC over features.

## Map and objective

Bounded bandwidth factors start at one; normalized scale weights start uniform.
Fourier draws never train. Concatenated fixed/adaptive blocks implement a convex
kernel mixture whose initial kernel agrees with existing seeded RFF (up to
rounding). The doubled feature dimension increases covariance storage/compute.

Reference bandwidths initialize once on reconstruction data and are checkpointed.
External EMA/clamping and phase bandwidth freezing must be disabled. Uninitialized
validation uses temporary baseline medians without writing state. Validation/test
observations never fit features.

For centered source/residual features a_i and b_i:

    C = mean_i a_i b_i^T
    H = ||C||_F^2
    h_i = a_i^T C b_i
    v1 = 4 Var_i(h_i)
    J = H / sqrt(v1 + variance_floor)

Minimize negative mean J on detached current-order support plus regularization
toward unit bandwidth factors/uniform weights. Differentiate both H and v1.
No null subtraction or permutations. v1 is an asymptotic alternative-variance
proxy, not null calibration near independence. Structural loss retains existing
null-ratio and transformation semantics.

## Lifecycle and limitations

Fit once per eligible reconstruction epoch before validation switches phases,
with an epoch-end fallback. Mid-epoch validation triggers fitting at its first
boundary. Sanity validation never fits. Phase/epoch guards prevent fitting after
a switch with a stale loader. Use active reconstruction fold A if available,
otherwise the active training dataset. Residuals use the structural policy in
evaluation mode, not reconstruction dropout. They are training residuals, not
guaranteed out-of-sample residuals.

Optimizer order: reconstruction, structure, features. Lightning checkpoints save
all optimizer states and registered feature parameters/buffers. Resume requires
the same backend/layout. New reconstruction phases retain feature weights but
reset optimizer moments; exact resume preserves moments. Old checkpoints work
unchanged with the fixed backend; old-to-adaptive migration is not provided.
Feature steps increment Lightning global_step; updates are logged separately.

Updates increment a feature version and clear HSIC caches. Structure keeps the
map fixed while refreshing covariance statistics per epoch. Validation uses the
learned map rather than falling back to the old RBF kernel.

V1 fitting supports one process, full float32/float64, and pairwise causal-only
aggregated HSIC. No distributed/mixed-precision fitting, joint-set features, or
deep networks. Cross-cycle l0/kappa HSIC gates are rejected: different learned
kernels are not comparable. No fixed-reference monitor is added yet.

`features/` logs power before/after, accepted steps, cumulative updates, version,
bandwidth/weight extrema and gradient norm. Nonfinite updates are skipped or
rolled back together with optimizer state.

The aggregated loss VALUE is intentionally constant within an epoch; its
minibatch gradient is a surrogate. That logging behavior is not evidence of
flat local geometry. Multi-seed landscape and recovery experiments are still
needed to establish practical improvements.
