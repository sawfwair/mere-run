import Foundation
import MereRunCore

/// Registers video-owned backends with the shared image generation API.
public enum MereRunVideoRuntime {
    /// Call once before using the Cosmos3-Super image backend.
    public static func registerImageBackends() {
        ImageGenerationOperation.registerCosmos3SuperGeneratorFactory {
            Cosmos3SuperImageGenerator()
        }
    }
}
