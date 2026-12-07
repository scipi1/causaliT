# Row max/rest causal loss

Enable in the training section of an ORDER_FIRST_5 pairwise configuration:

```yaml
anti_adjacency_aggregation: row_max_rest
anti_adjacency_test: pairwise
anti_adjacency_terms: causal
anti_adjacency_mode: causal_only
anti_adjacency_support: order
anti_adjacency_nd: hard
gradient_flow:
  detach:
    order_scores: [order_loss.weight, exclusion]
    struct_gate: [exclusion]
```

(The order test mask is detached through `gradient_flow`; see
`GRADIENT_FLOW.md`.)

The default, `pair_mean`, preserves the existing objective. Both ordinary
minibatch evaluation and epoch-level RFF aggregation support the new mode.
Do not enable it on the joint variants.

For each residual, collect the transformed, null-normalized causal pair
terms against its tested predecessors. Average the maximum and the mean
of all remaining entries with weights 1/2 each. A singleton contributes
its sole value. Empty rows are excluded. Finally average nonempty rows.
With tied maxima, one maximum value is subtracted from the row sum and
the max gradient is shared among ties. Dropped pairs are excluded.

The order test mask must be detached. Regression-path gradients still
train the order under hard_st sampling. With epoch aggregation, max/rest
coefficients are frozen from the full-fold statistics for that epoch.
Logging C/A remain pair-mean diagnostics; causal_log_term is the actual
new objective. Values are not directly comparable to pair_mean losses.