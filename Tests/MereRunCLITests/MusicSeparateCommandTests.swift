@testable import MereRunCLI
import MereRunCore
import XCTest

final class MusicSeparateCommandTests: XCTestCase {
    func testDefaultsUsePinnedViperXModel() throws {
        let command = try MusicSeparate.parse(["mix.wav"])
        XCTAssertEqual(command.audio, "mix.wav")
        XCTAssertEqual(command.model, ModelResolver.ModelID.roFormerViperX1297.rawValue)
        XCTAssertNil(command.overlap)
        XCTAssertEqual(command.dtype, "float16")
        XCTAssertNoThrow(try command.validate())
    }

    func testRejectsInvalidOverlapAndComputeType() throws {
        XCTAssertThrowsError(try MusicSeparate.parse(["mix.wav", "--overlap", "11"]))
        XCTAssertThrowsError(try MusicSeparate.parse(["mix.wav", "--dtype", "bfloat16"]))
    }

    func testParsesPinnedFourStemModel() throws {
        let command = try MusicSeparate.parse([
            "mix.wav",
            "--model", ModelResolver.ModelID.roFormerFourStem.rawValue,
            "--overlap", "4",
        ])
        XCTAssertEqual(command.model, ModelResolver.ModelID.roFormerFourStem.rawValue)
        XCTAssertEqual(command.overlap, 4)
        XCTAssertNoThrow(try command.validate())
    }

    func testRejectsOverlapThatDoesNotDivideFourStemChunk() {
        XCTAssertThrowsError(try MusicSeparate.parse([
            "mix.wav",
            "--model", ModelResolver.ModelID.roFormerFourStem.rawValue,
            "--overlap", "8",
        ]))
    }

    func testParsesPinnedMelBandRestorationModels() throws {
        let dereverb = try MusicSeparate.parse([
            "room.wav",
            "--model", ModelResolver.ModelID.melRoFormerDereverb.rawValue,
        ])
        XCTAssertNoThrow(try dereverb.validate())

        let denoise = try MusicSeparate.parse([
            "noisy.wav",
            "--model", ModelResolver.ModelID.melRoFormerDenoise.rawValue,
        ])
        XCTAssertNil(denoise.overlap)
        XCTAssertNoThrow(try denoise.validate())
    }

    func testParsesPinnedDeFormerModelsAndBFloat16ComputeType() throws {
        for modelID in [
            ModelResolver.ModelID.deformerSmall,
            .deformerMedium,
            .deformerPaper,
            .deformerPaperAdv,
        ] {
            let command = try MusicSeparate.parse([
                "mix.wav",
                "--model", modelID.rawValue,
                "--dtype", "bfloat16",
                "--overlap", "4",
            ])
            XCTAssertEqual(command.model, modelID.rawValue)
            XCTAssertEqual(command.dtype, "bfloat16")
            XCTAssertEqual(command.overlap, 4)
            XCTAssertNoThrow(try command.validate())
        }

        XCTAssertThrowsError(try MusicSeparate.parse([
            "mix.wav",
            "--model", ModelResolver.ModelID.deformerSmall.rawValue,
            "--overlap", "11",
        ]))
    }
}
