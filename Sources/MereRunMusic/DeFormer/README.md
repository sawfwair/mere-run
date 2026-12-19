# DeFormer

Native Swift/MLX implementation of Meta FAIR's 12-stem **DeFormer** music source separation architecture (`facebook/DeFormer`).

- `DeFormerDSP.swift`: PyTorch-compatible centered, reflect-padded, normalized rectangular-window STFT/iSTFT and floored periodic Hann overlap-add windowing.
- `DeFormerLayers.swift`: Band-split sparse down/up-sampling (`BandSplitDown`, `BandSplitUp`, `GatedConvStack`, `PerSlotReadout`), `DeMixBottleneck`, `AxialJointBlock`, `JointFusionLayer`, QK-RMSNorm, and 2-axis FIS-RoPE attention.
- `DeFormerModel.swift`: Full native `Module` graph and direct `.pt` checkpoint weight loader over `PyTorchStateDictArchive` (zero Python or PyTorch runtime dependencies).
- `DeFormerSeparator.swift`: Whole-song overlap-add separation with realised-weight normalization and optional stem selection across all 12 instrument-family stems (`drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, `strings`).
