import ArgumentParser

struct Vision: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "vision",
        abstract: "Analyze visual media, extract text, and convert raster images to SVG.",
        subcommands: [
            VisionEmbed.self,
            VisionCaption.self,
            VisionInspect.self,
            VisionFace.self,
            VisionGround.self,
            VisionServe.self,
            VisionSegment.self,
            VisionTrack.self,
            VisionTrackLive.self,
            VisionWatch.self,
            VisionPose.self,
            VisionFlow.self,
            VisionDepth.self,
            VisionDepthVideo.self,
            VisionGeometry.self,
            VisionGeometryMultiView.self,
            VisionImageTo3D.self,
            VisionImageTo3DTrellis2.self,
            VisionImageTo3DIdol.self,
            VisionImageTo3DFLiTo.self,
            VisionImageTo3DMultiview.self,
            VisionOCR.self,
            VisionVectorize.self,
        ]
    )
}
