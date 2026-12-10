#if os(macOS) && arch(arm64)
import CMereRunMagenta

struct MagentaRT3Native {
    typealias Diagnostics = UnsafeMutablePointer<CChar>

    private let library: MagentaNativeLibrary
    let create: @convention(c) (UnsafePointer<CChar>, Diagnostics, Int) -> OpaquePointer?
    let destroy: @convention(c) (OpaquePointer) -> Void
    let setText: @convention(c) (OpaquePointer, UnsafePointer<CChar>, Diagnostics, Int) -> Int32
    let setStyleAudio: @convention(c) (OpaquePointer, UnsafePointer<Float>, Int, Diagnostics, Int) -> Int32
    let process: @convention(c) (
        OpaquePointer, UnsafePointer<Float>, UnsafeMutablePointer<Float>, mrt3_controls_t, Diagnostics, Int
    ) -> Int32

    init() throws {
        let library = try MagentaNativeLibrary(.rt3)
        self.library = library
        create = try library.symbol("mrt3_engine_create")
        destroy = try library.symbol("mrt3_engine_destroy")
        setText = try library.symbol("mrt3_engine_set_text")
        setStyleAudio = try library.symbol("mrt3_engine_set_style_audio")
        process = try library.symbol("mrt3_engine_process")
    }
}
#endif
