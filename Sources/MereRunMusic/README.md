# MereRunMusic

Music generation, sound-effects synthesis, stem separation, music transcription, and audio super-resolution runtimes carved out of `MereRunCore`.

- `ACEMusic/` runs the native ACE Music V1 Flash song pipeline.
- `ACEStep/`, `MiniMaxMusic3/`, `YuE2/`, and `MagentaRT2/` cover music
  generation, adapter training, and realtime music synthesis.
- `MagentaRT3/` generates accompaniment from audio files or live input on
  Apple Silicon macOS. This target loads the Magenta runtimes from the model store.
- `MuScriptor/`, `RoFormer/`, and `DeFormer/`: music transcription, BS-RoFormer / MelBand-RoFormer stem separation and restoration, and Meta FAIR's 12-stem DeFormer source separation.
- `MMAudio/` and `Woosh/`: video-to-audio and text-to-SFX generation.
- `APBWE/` and `UniverSR/`: audio bandwidth extension and restoration.
- `MusicWaveformAdapter.swift`: shared waveform adaptation over `AudioCore`.

Model catalog metadata, checkpoint pins, and bundled config definitions (`*Resources`, `*Configuration`, `ACEStepTask`) remain in `MereRunCore` so model discovery and validation stay centralized while `MereRunCore` no longer depends on `AudioCore`, `MereRunSheetSageModel`, or `magentart`.
