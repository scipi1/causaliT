# Structural learning diagnostics

Enabled by default for AttentionSelectorForecaster with gradient routing,
including the unrolled structural gradient path. Shared reconstruction/selector
parameters are excluded. Automatic mixed-loss optimization is not instrumented:
its gradients cannot be labeled structural-only.

```yaml
training:
  structural_dynamics:
    enabled: true
    beta: 0.95
    warmup: 5
    eps: 1.0e-8
    lags: [1, 10, 100]  # Default; set [] to disable lag history.
```

Metrics use `struct/dynamics/`, with global summaries and additional summaries
under each named structural parameter tensor:

- `grad_snr_median`, `grad_snr_std`: coordinate amplitude SNR summaries.
  SNR = abs(EMA mean) / (sqrt(EMA variance) + eps). Moments use normalized
  exponential weights (bias correction). Standard deviation is population std.
  Suppressed until `warmup` gradient observations have been collected.
- `innovation_autocorr_lag1`: normalized EMA inner product of successive
  innovations, where innovation = gradient - previous EMA mean. Undefined
  zero-energy correlations are omitted. This is an uncentered innovation
  correlation, not an additional Pearson centering of the innovations.
- `msd_history`: exact mean squared distance per coordinate from the current
  parameters to all preceding observed states, including the initial state.
- `msd_initial`: mean squared distance per coordinate from phase initialization.
- `update_msd`: mean squared displacement of the last completed update.
- `msd_lag_N`: mean squared displacement over N structural updates. Lags 1,
  10, and 100 are enabled by default and appear once enough history exists.

Gradients are observed after structural backward/surgery and before nodewise
masking and optimizer clipping/noise. Parameter motion is measured after both
optimizer steps, frozen-row restoration, and centroid commits. No extra
backward pass is performed and gradients are not modified. Missing/nonfinite
gradients are omitted and break lag-one innovation adjacency.

Statistics advance only on routed steps with a structural gradient. All state
is detached and uses float64 for numerical stability. Historical MSD uses
Welford moments and O(D) memory, without storing the full trajectory. Optional
lag history uses O(D * max(lags)) memory. Metrics are step-only and follow the
configured Lightning logger interval. Distributed metrics are rank-local;
they are not aggregated across ranks by these diagnostics.

Adaptive phase transitions reset the history, except when resuming a phase.
Checkpoint hooks persist running statistics for resume. Keep diagnostic
settings unchanged when resuming a saved history.

For drift versus diffusion, compare lagged MSD growth: approximately linear
growth in lag suggests diffusion, while quadratic growth suggests persistent
drift. Changing objectives, parameter constraints, and optimizer schedules can
also affect this scaling, so these are diagnostics rather than classifications.