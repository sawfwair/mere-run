# Nemotron Decision

`NemotronDecisionOperation` validates the pinned snapshot, tokenizes ordered requests and maps each readout to candidate probabilities. Keep plan positions and token usage in logical read coordinates.

`NemotronDecisionModel` evaluates the bidirectional transformer. Independent questions each get a complete state and a fresh position origin. They can share projection dispatches if their attention slices remain disjoint. In the shared layout the first slice contains the state. Each suffix sees that state and itself.

`DecisionProjection` handles mixed ModelOpt weights. `DecisionKernels` specializes the M5 Max path. Preserve activation rounding, block and global scales, and the order of accumulation. Replacing packed NVFP4 with a dense BF16 matrix multiply can change probabilities even with correctly decoded weights.

Run `swift test --filter NemotronDecision` for request, layout and scale tests. Set `MERERUN_TEST_MLX_DEVICE=gpu` and `MERERUN_TEST_NEMOTRON_DECISION` to the original snapshot directory for comparisons with the reference path. See [the runtime guide](../../../docs/runtime/nemotron-decision.md).
