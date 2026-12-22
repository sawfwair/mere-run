#if os(macOS) && arch(arm64)
struct MagentaRT2Native {
    typealias Engine = OpaquePointer
    typealias Action = @convention(c) (Engine) -> Void
    typealias SetInteger = @convention(c) (Engine, Int32) -> Void
    typealias SetFloat = @convention(c) (Engine, Float) -> Void
    typealias Status = @convention(c) (Engine) -> Int32

    private let library: MagentaNativeLibrary

    let create: @convention(c) () -> Engine?
    let destroy: Action
    let initAssets: @convention(c) (Engine, UnsafePointer<CChar>, UnsafePointer<CChar>) -> Bool
    let loadModel: @convention(c) (Engine, UnsafePointer<CChar>) -> Bool
    let prefillSilence: @convention(c) (Engine, Int32) -> Bool
    let resetState: Action
    let setTextPrompt: @convention(c) (Engine, UnsafePointer<CChar>) -> Void
    let textEncoderStatus: Status
    let quantizerStatus: Status
    let generateFrame: @convention(c) (Engine, UnsafeMutablePointer<Float>?, UnsafeMutablePointer<Float>?, Int32) -> Bool
    let setTemperature: SetFloat
    let setTopK: SetInteger
    let setCFGMusicCoCa: SetFloat
    let setCFGNotes: SetFloat
    let setCFGDrums: SetFloat
    let setDrumless: @convention(c) (Engine, Bool) -> Void
    let setUnmaskWidth: SetInteger
    let setMusicCoCaTokenCount: SetInteger
    let setSeedRotation: SetInteger
    let setNoteOn: SetInteger
    let setNoteOff: SetInteger
    let setOnsetMode: SetInteger

    init(modelID: String) throws {
        let library = try MagentaNativeLibrary(.rt2, modelID: modelID)
        func engineFunction<Function>(_ suffix: String) throws -> Function {
            try library.symbol("mrt2_engine_" + suffix)
        }

        self.library = library
        create = try engineFunction("create")
        destroy = try engineFunction("destroy")
        initAssets = try engineFunction("init_assets")
        loadModel = try engineFunction("load_model")
        prefillSilence = try engineFunction("prefill_silence")
        resetState = try engineFunction("reset_state")
        setTextPrompt = try engineFunction("set_text_prompt")
        textEncoderStatus = try engineFunction("get_text_encoder_status")
        quantizerStatus = try engineFunction("get_quantizer_status")
        generateFrame = try engineFunction("generate_frame")
        setTemperature = try engineFunction("set_temperature")
        setTopK = try engineFunction("set_top_k")
        setCFGMusicCoCa = try engineFunction("set_cfg_musiccoca")
        setCFGNotes = try engineFunction("set_cfg_notes")
        setCFGDrums = try engineFunction("set_cfg_drums")
        setDrumless = try engineFunction("set_drumless")
        setUnmaskWidth = try engineFunction("set_unmask_width")
        setMusicCoCaTokenCount = try engineFunction("set_musiccoca_token_count")
        setSeedRotation = try engineFunction("set_seed_rotation")
        setNoteOn = try engineFunction("set_note_on")
        setNoteOff = try engineFunction("set_note_off")
        setOnsetMode = try engineFunction("set_onset_mode")
    }
}
#endif
