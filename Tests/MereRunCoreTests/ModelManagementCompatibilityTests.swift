import Foundation
import MereRunContract
import MereRunCore
import XCTest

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

    func testSDKModelValuesStayOpenToFutureFamilies() throws {
        // A closed enum here would let clients compile an exhaustive switch that the
        // next model addition silently makes source-incompatible.
        func check<ID: RawRepresentable & CaseIterable & Hashable & Sendable>(_ type: ID.Type) throws
        where ID.RawValue == String, ID.AllCases == [ID] {
            let values = ID.allCases
            let example = try XCTUnwrap(values.first)
            XCTAssertEqual(Mirror(reflecting: example).displayStyle, .struct, "\(type)")
            XCTAssertEqual(Set(values.map(\.rawValue)).count, values.count)
            for value in values {
                XCTAssertEqual(ID(rawValue: value.rawValue), value)
            }
            XCTAssertNil(ID(rawValue: "not-a-registered-value"))
        }

        try check(MereRunModelManifest.Engine.self)
        try check(MereRunModelManifest.Family.self)
        try check(MereRunModelManifest.Capability.self)
        try check(ManagedModelValidationKind.self)
        try check(RuntimeServingEngine.self)
        try check(MereRunCapabilityCatalog.TextChatFamily.self)
    }

    func testServingEnginesKeepTheirSingleStringEncoding() throws {
        let engines = RuntimeServingEngine.allCases
        let encoded = try JSONEncoder().encode(engines)
        XCTAssertEqual(try JSONDecoder().decode([String].self, from: encoded), engines.map(\.rawValue))
        XCTAssertEqual(try JSONDecoder().decode([RuntimeServingEngine].self, from: encoded), engines)
        XCTAssertThrowsError(try JSONDecoder().decode(RuntimeServingEngine.self, from: Data(#""unknown-engine""#.utf8)))
        XCTAssertEqual(RuntimeServingEngine.textChatQ35.rawValue, "text-chat-q35")
        XCTAssertEqual(RuntimeServingEngine.textChatQ35.canonical, .textChatQ36)
    }

    func testPortableRoutingAgreesWithModelKitForEveryFormerID() throws {
        typealias Catalog = MereRunCapabilityCatalog
        let chat = try XCTUnwrap(Catalog.textChat.routing)
        for (previous, model) in ManagedModelID.legacyAliases {
            let id = model.rawValue
            let expected = chat.families.first { $0.models.contains(id) }?.id
            XCTAssertEqual(Catalog.TextChatFamily(managedModel: previous)?.rawValue, expected, previous)
            XCTAssertEqual(Catalog.TextChatFamily(managedModel: id)?.rawValue, expected, id)
            for command in Catalog.document.commands {
                guard let routing = command.routing else { continue }
                let owners = routing.families.filter { $0.models.contains(id) }
                guard !owners.isEmpty || routing.identifiedModels.contains(id) || routing.excludedModel(id: id) != nil else {
                    continue
                }
                let flags = Set(routing.modelFlags + owners.compactMap(\.modelFlag))
                let selections = owners.map { $0.selectors.flatMap(command.arguments(satisfying:)) }
                for selectors in Set(selections + [[]]) {
                    for flag in flags {
                        func resolve(_ value: String) -> MereRunFamilyResolution {
                            let args = selectors + [flag, value]
                            return command.resolveFamily(MereRunCommandInvocation(capability: command, arguments: args))
                        }
                        XCTAssertEqual(resolve(previous), resolve(id), "\(command.id) \(selectors) \(flag) \(previous)")
                    }
                }
            }
        }
    }

    func testCoreRetainsModelTypesAndRuntimeTemplates() {
        let id: ModelResolver.ModelID = .kleinNano
        let portableID: ManagedModelID = id
        let manifest: MereRunCore.MereRunModelManifest = .template(for: id)
        XCTAssertEqual(manifest.id, portableID.rawValue)
        XCTAssertEqual(manifest.engine, .flux2Klein)
    }
}
