import XCTest
import MereRunCore

final class ModelManagementCompatibilityTests: XCTestCase {
    func testModelResolverIDsSupportClientSwitchesWithAFallback() throws {
        func displayName(for id: ModelResolver.ModelID) -> String {
            switch id {
            case .kleinNano: "FLUX.2 Klein 4B 4-bit"
            default: id.rawValue
            }
        }

        let newerID = try XCTUnwrap(ManagedModelID(rawValue: "music-separate-deformer-m"))
        XCTAssertEqual(displayName(for: .kleinNano), "FLUX.2 Klein 4B 4-bit")
        XCTAssertEqual(displayName(for: newerID), "music-separate-deformer-m")
        XCTAssertEqual(newerID, ModelResolver.ModelID.deformerMedium)
    }

    func testCoreRetainsModelTypesAndRuntimeTemplates() {
        let id: ModelResolver.ModelID = .kleinNano
        let portableID: ManagedModelID = id
        let manifest: MereRunCore.MereRunModelManifest = .template(for: id)
        XCTAssertEqual(manifest.id, portableID.rawValue)
        XCTAssertEqual(manifest.engine, .flux2Klein)
    }
}
