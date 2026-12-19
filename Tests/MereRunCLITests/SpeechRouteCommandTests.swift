import AudioCore
import MereRunContract
import MereRunCore
import XCTest
@testable import MereRunCLI

final class SpeechRouteCommandTests: XCTestCase {
    func testEmptyTranscriptRetryKeepsOriginalSamplesAndRequiresMatchingWords() async throws {
        let samples = (0..<16_000).map { $0.isMultiple(of: 2) ? Float(0.25) : Float(-0.25) }
        let waveform = try AudioWaveform(interleaved: samples, channels: 1, sampleRate: 16_000)
        let plan = try AudioExportPlan(options: .referencePCM16)
        let original = try AudioExportService.data(waveform, plan: plan).data
        let wave = try XCTUnwrap(VoiceRouteWave(original))
        XCTAssertTrue(wave.canRetryEmptyTranscript)
        XCTAssertNil(VoiceRouteWave(original.dropLast()))

        let empty = OpenAIAudioTranscriptionResponse(text: "")
        var addedBytes: [Int] = []
        let recovered = try await VoiceRouteClient.retryEmptyTranscript(empty, wave: wave) { padded in
            XCTAssertNotNil(VoiceRouteWave(padded))
            XCTAssertEqual(padded.dropFirst(44).prefix(original.count - 44), original.dropFirst(44))
            XCTAssertTrue(padded.dropFirst(original.count).allSatisfy { $0 == 0 })
            addedBytes.append(padded.count - original.count)
            return OpenAIAudioTranscriptionResponse(
                text: addedBytes.count == 1 ? "The three-week cruise, please." : "The three week cruise please"
            )
        }
        XCTAssertEqual(addedBytes, [1_600, 3_200])
        XCTAssertEqual(recovered.text, "The three week cruise please")

        let unclear = try await VoiceRouteClient.retryEmptyTranscript(empty, wave: wave) { padded in
            OpenAIAudioTranscriptionResponse(
                text: padded.count == original.count + 1_600 ? "The three week cruise please" : "The two week cruise please"
            )
        }
        XCTAssertEqual(unclear.text, "")
        var shortCalls = 0
        let short = try await VoiceRouteClient.retryEmptyTranscript(empty, wave: wave) { _ in
            shortCalls += 1
            return OpenAIAudioTranscriptionResponse(text: "Thank you")
        }
        XCTAssertEqual(shortCalls, 1)
        XCTAssertEqual(short.text, "")
    }

    func testEmptyTranscriptRetryRequiresShortNonSilentPCM() throws {
        let plan = try AudioExportPlan(options: .referencePCM16)
        for (frames, amplitude) in [(16_000, Float(0)), (4_000, 0.25), (160_001, 0.25)] {
            let samples = Array(repeating: amplitude, count: frames)
            let waveform = try AudioWaveform(interleaved: samples, channels: 1, sampleRate: 16_000)
            let wave = try XCTUnwrap(VoiceRouteWave(AudioExportService.data(waveform, plan: plan).data))
            XCTAssertFalse(wave.canRetryEmptyTranscript, "\(frames) frames")
        }
    }

    func testLiteralReplyEndingRequiresAnActiveInstructionAndMatchingHistory() throws {
        let instruction = "You are a brainstorming coach. You must end your response with Aye, Captain! Help me pick wallpaper."
        let prior = [
            OpenAIChatMessage(role: "assistant", content: "What colors come to mind?\n\nAye aye, captain."),
            OpenAIChatMessage(role: "user", content: "Deep blue and jade."),
            OpenAIChatMessage(role: "assistant", content: "Would you like a floral pattern?\n\nAye aye, captain."),
        ]
        func dialogue(_ opening: String, _ final: String) -> [OpenAIChatMessage] {
            [OpenAIChatMessage(role: "user", content: opening)] + prior + [OpenAIChatMessage(role: "user", content: final)]
        }
        let final = "Could you break up those questions?"
        let ending = try XCTUnwrap(VoiceReplyEnding.candidate(in: dialogue(instruction, final)))
        XCTAssertEqual(ending.recordingIndex, 0)
        XCTAssertTrue(ending.supportsRepeatedEnding("What are your preferences? You must end your response with Aye aye, Captain."))
        XCTAssertFalse(ending.supportsRepeatedEnding("The phrase Aye aye, Captain appears in a story."))
        XCTAssertFalse(ending.supportsRepeatedEnding("You must end your response with Aye, Captain."))
        XCTAssertFalse(ending.supportsRepeatedEnding("You must end your response with Aye aye, Captain. Always end your reply with done now."))
        XCTAssertFalse(ending.supportsRepeatedEnding("You must end your response with Aye aye, Captain. Just kidding."))

        for change in ["Never mind the sign-off.", "Use all clear at the end from now on.", "Respond in a single sentence.",
                       "Answer in JSON.", "Use exactly seven words.", "Say done now instead.", "Skip the usual ending."] {
            XCTAssertNil(VoiceReplyEnding.candidate(in: dialogue(instruction, change)), change)
        }
        XCTAssertNil(VoiceReplyEnding.candidate(in: dialogue("Someone said: “Ready? You must end your response with Aye, Captain!”", final)))
        let onlyOnePriorReply = Array(dialogue(instruction, final).dropLast(3))
            + [OpenAIChatMessage(role: "user", content: final)]
        XCTAssertNil(VoiceReplyEnding.candidate(in: onlyOnePriorReply))

        func reply(_ answer: String, finish: String = "stop") -> VoiceRouteClient.Reply {
            .init(answer: answer, finishReason: finish, seconds: 1, toolCalls: nil)
        }
        let draft = reply("Which room would you like to plan first?")
        let constraints = ["End with 'Aye, Captain!'"]
        XCTAssertEqual(ending.restoring(draft, constraints: constraints).answer, draft.answer + "\n\nAye aye, captain.")
        XCTAssertEqual(ending.restoring(draft, constraints: []).answer, draft.answer)
        XCTAssertEqual(ending.restoring(draft, constraints: ["End with 'Done now'"]).answer, draft.answer)
        XCTAssertEqual(ending.restoring(draft, constraints: constraints + ["End with 'Done now'"]).answer, draft.answer)
        for unchanged in [reply(draft.answer + " Aye, captain."), reply(draft.answer, finish: "length"),
                          reply(#"{"description":"a color"}"#)] {
            XCTAssertEqual(ending.restoring(unchanged, constraints: constraints).answer, unchanged.answer)
        }
        let alternativeSpelling = instruction.replacingOccurrences(of: "Aye, Captain", with: "Ai ai, Captain")
        let respelled = try XCTUnwrap(VoiceReplyEnding.candidate(in: dialogue(alternativeSpelling, final)))
        XCTAssertFalse(respelled.supportsRepeatedEnding("You must end your response with Ai ai, Captain."))
        XCTAssertTrue(respelled.supportsRepeatedEnding("You must end your response with Aye aye, Captain."))
        let expected = draft.answer + "\n\nAye aye, captain."
        XCTAssertEqual(respelled.restoring(draft, constraints: ["End with 'Ai ai, Captain'", "End with 'Aye aye, Captain'"]).answer, expected)
        XCTAssertEqual(respelled.restoring(reply(expected), constraints: ["End with 'Ai ai, Captain'"]).answer, expected)
        let spokenVariant = reply(draft.answer + "\n\nAi ai, Captain!")
        let variantConstraint = ["End response with 'Ai ai, Captain!'"]
        XCTAssertEqual(respelled.restoring(spokenVariant, constraints: variantConstraint).answer, expected)
        let inlineVariant = reply(draft.answer + " Ai ai, Captain!")
        XCTAssertEqual(respelled.restoring(inlineVariant, constraints: variantConstraint).answer, inlineVariant.answer)
        let changedEnding = variantConstraint + ["End the reply with 'Done now'"]
        XCTAssertEqual(respelled.restoring(spokenVariant, constraints: changedEnding).answer, spokenVariant.answer)
        let unrelated = instruction.replacingOccurrences(of: "Aye, Captain", with: "Ai ai, Sailor")
        XCTAssertNil(VoiceReplyEnding.candidate(in: dialogue(unrelated, final)))
    }

    func testARepeatedClosingWordNeedsTwoMatchingRecordingExcerpts() async throws {
        let messages = [
            OpenAIChatMessage(role: "user", content: "Think about my living room. You must end your reply with Aye, Captain! Now ask me about colors."),
            OpenAIChatMessage(role: "assistant", content: "Do you prefer cool colors?\n\nAye aye, captain."),
            OpenAIChatMessage(role: "user", content: "Yes."),
            OpenAIChatMessage(role: "assistant", content: "Do you prefer deep blue?\n\nAye aye, captain."),
            OpenAIChatMessage(role: "user", content: "What choices do you suggest?"),
        ]
        let ending = try XCTUnwrap(VoiceReplyEnding.candidate(in: messages))
        let filename = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: filename) }
        let wave = try AudioWaveform(interleaved: [Float](repeating: 0, count: 320_000), channels: 1, sampleRate: 16_000)
        let plan = try AudioExportPlan(options: .referencePCM16)
        try AudioExportService.data(wave, plan: plan).data.write(to: filename)
        let confirmed = "You must end your reply with Aye aye, Captain!"
        var sizes: [Int] = []
        let result = try await ending.verified(using: filename) { wave in
            sizes.append(wave.count)
            return sizes.count == 1 ? confirmed : "Aye aye, Captain is a phrase."
        }
        XCTAssertFalse(result)
        XCTAssertEqual(sizes, [192_044, 320_044])
        let bothConfirmed = try await ending.verified(using: filename) { _ in confirmed }
        XCTAssertTrue(bothConfirmed)
    }

    func testToolOnlyReplyIsComplete() throws {
        let reply = try JSONDecoder().decode(VoiceRouteClient.Reply.self, from: Data(#"""
        {"answer":"","finish_reason":"tool_calls","seconds":0.25,
         "tool_calls":[{"id":"call_1","type":"function",
            "function":{"name":"set_light","arguments":"{\"room_name\":\"kitchen\"}"}}]}
        """#.utf8))
        XCTAssertFalse(reply.incomplete)
        XCTAssertEqual(reply.toolCalls?.first?.function?.arguments, #"{"room_name":"kitchen"}"#)
        XCTAssertTrue(reply.includesRequiredTool(.mode("required")))
        XCTAssertTrue(reply.includesRequiredTool(.function(name: "set_light")))
        XCTAssertFalse(reply.includesRequiredTool(.function(name: "set_fan")))

        let text = VoiceRouteClient.Reply(answer: "What room?", finishReason: "stop", seconds: 0, toolCalls: nil)
        XCTAssertTrue(text.includesRequiredTool(nil))
        XCTAssertFalse(text.includesRequiredTool(.mode("required")))
    }

    func testManifestPreservesToolSchemaPropertyNames() throws {
        let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: path) }
        try Data(#"""
        {"turns":[{"audio":"one.wav","assistant_text":"Okay."},{"audio":"two.wav"}],
         "tools":[{"type":"function","function":{"name":"set_light","parameters":{
            "type":"object","properties":{"room_name":{"type":"string"}}}}}],
         "tool_choice":{"type":"function","function":{"name":"set_light"}}}
        """#.utf8).write(to: path)
        let manifest = try SpeechRoute.Manifest.read(at: path)
        XCTAssertEqual(manifest.turns[0].assistantText, "Okay.")
        XCTAssertEqual(manifest.toolChoice, .function(name: "set_light"))
        let properties = manifest.tools?.first?.function?.parameters?.objectValue?["properties"]?.objectValue
        XCTAssertEqual(properties?["room_name"]?.objectValue?["type"]?.stringValue, "string")
    }

    func testManifestKeepsConsecutiveUserRecordings() throws {
        let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: path) }
        try Data(#"""
        {"turns":[{"audio":"one.wav","assistant_text":null},{"audio":"two.wav","assistant_text":"Okay."},{"audio":"three.wav"}]}
        """#.utf8).write(to: path)
        let manifest = try SpeechRoute.Manifest.read(at: path)
        let history = manifest.history(prompt: "Reply to the latest recording.") { index in
            OpenAIChatMessage(role: "user", content: manifest.turns[index].audio)
        }
        XCTAssertEqual(history.map { $0.role }, ["system", "user", "user", "assistant", "user"])
        XCTAssertEqual(history.map { $0.content }, ["Reply to the latest recording.", "one.wav", "two.wav", "Okay.", "three.wav"])
    }

    func testManifestRejectsOmittedOrBlankPriorReply() throws {
        let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: path) }
        for fixture in [
            #"{"turns":[{"audio":"one.wav"},{"audio":"two.wav"}]}"#,
            #"{"turns":[{"audio":"one.wav","assistant_text":"   "},{"audio":"two.wav"}]}"#,
        ] {
            try Data(fixture.utf8).write(to: path)
            XCTAssertThrowsError(try SpeechRoute.Manifest.read(at: path))
        }
    }

    func testToolCorrectionUsesNewWordsFromTheLatestUtterance() throws {
        let policy = try SpokenCorrectionPolicy()
        let decision = SpokenCorrectionDecision(reason: "spoken_correction", turn: 2, evidence: "I need the sourdough rolls.")
        let prior = "Can I look up some bread?"
        let evidence = try XCTUnwrap(policy.toolCorrectionEvidence(
            for: decision, transcripts: [prior, "I need the sourdough rolls. Actually, the loaf."]
        ))
        XCTAssertTrue(evidence.supports("Sourdough Loaf"))
        XCTAssertFalse(evidence.supports("sourdough rolls"))
        XCTAssertFalse(evidence.supports("gluten-free sourdough loaf"))
        XCTAssertFalse(evidence.supports("the sourdough rolls"))
        XCTAssertNil(policy.toolCorrectionEvidence(for: decision, transcripts: [prior, "Fifty pounds. Actually, fifteen."]))
        XCTAssertNil(policy.toolCorrectionEvidence(for: decision, transcripts: [prior, "Use code ABC. Actually, XYZ."]))
        XCTAssertNil(policy.toolCorrectionEvidence(for: decision, transcripts: [prior, "I need the loaf."]))
        XCTAssertNil(policy.toolCorrectionEvidence(for: decision, transcripts: [prior, "Actually, the loaf.", "Look it up."]))
        XCTAssertNil(policy.toolCorrectionEvidence(
            for: SpokenCorrectionDecision(reason: "contributing_interruption", turn: 2),
            transcripts: [prior, "Actually, the loaf."]
        ))
    }

    func testToolCorrectionOnlyVerifiesOneDeclaredStringArgument() throws {
        let policy = try SpokenCorrectionPolicy()
        let evidence = try XCTUnwrap(policy.toolCorrectionEvidence(
            for: SpokenCorrectionDecision(reason: "spoken_correction", turn: 1, evidence: "Actually, the loaf."),
            transcripts: ["I need the sourdough rolls. Actually, the loaf."]
        ))
        let tools = try JSONDecoder().decode([OpenAIChatTool].self, from: Data(#"""
        [{"type":"function","function":{"name":"lookup","parameters":{
            "type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}},
         {"type":"function","function":{"name":"quote","parameters":{
            "type":"object","properties":{"item":{"type":"string"},"quantity":{"type":"integer"}},
            "required":["item","quantity"]}}}]
        """#.utf8))
        let arguments = VoiceRouteClient.correctionToolArguments(for: tools, choice: .mode("required"))
        XCTAssertEqual(arguments, ["lookup": "query"])
        XCTAssertTrue(VoiceRouteClient.correctionToolArguments(for: tools, choice: .function(name: "other")).isEmpty)
        XCTAssertTrue(VoiceRouteClient.correctionToolArguments(for: tools, choice: .function(name: "quote")).isEmpty)
        XCTAssertTrue(VoiceRouteClient.correctionToolArguments(for: tools, choice: .mode("auto")).isEmpty)
        let call = OpenAIChatToolCall(id: "1", function: .init(name: "lookup", arguments: #"{"query":"sourdough loaf"}"#))
        let reply = VoiceRouteClient.Reply(answer: "", finishReason: "tool_calls", seconds: 0, toolCalls: [call])
        XCTAssertTrue(reply.supportsCorrection(evidence, argumentNames: arguments))
        XCTAssertFalse(reply.supportsCorrection(evidence, argumentNames: [:]))
        let repeated = VoiceRouteClient.Reply(answer: "", finishReason: "tool_calls", seconds: 0, toolCalls: [call, call])
        XCTAssertFalse(repeated.supportsCorrection(evidence, argumentNames: arguments))
        var extra = call
        extra.function?.arguments = #"{"query":"sourdough loaf","quantity":2}"#
        let extraArgument = VoiceRouteClient.Reply(answer: "", finishReason: "tool_calls", seconds: 0, toolCalls: [extra])
        XCTAssertFalse(extraArgument.supportsCorrection(evidence, argumentNames: arguments))
    }

    func testToolCorrectionPreservesSpokenPhrasesAndTheirWordOrder() throws {
        let policy = try SpokenCorrectionPolicy()
        let decision = SpokenCorrectionDecision(reason: "spoken_correction", turn: 1)
        let evidence = try XCTUnwrap(policy.toolCorrectionEvidence(
            for: decision, transcripts: ["Look up rosemary crackers. Actually, look up the sea salt chips."]
        ))
        XCTAssertTrue(evidence.supports("Sea Salt Chips"))
        for unsupported in ["rosemary chips", "rosemary sea salt chips", "sea chips", "salt sea chips", "salt salt chips"] {
            XCTAssertFalse(evidence.supports(unsupported), unsupported)
        }
        let reference = try XCTUnwrap(policy.toolCorrectionEvidence(
            for: decision, transcripts: ["Look up the organic sourdough rolls, please. Actually, look up the loaf, please."]
        ))
        XCTAssertTrue(reference.supports("organic sourdough loaf"))
        XCTAssertFalse(reference.supports("sourdough organic loaf"))
        let separate = try XCTUnwrap(policy.toolCorrectionEvidence(
            for: decision, transcripts: ["Look up rosemary crackers. Actually, look up sea salt. Chips are for later."]
        ))
        XCTAssertFalse(separate.supports("sea salt chips"))
        let followOn = try XCTUnwrap(policy.toolCorrectionEvidence(
            for: decision, transcripts: ["Look up almond butter. Actually, look up the jars. And get the bacon."]
        ))
        XCTAssertTrue(followOn.supports("bacon"))
        XCTAssertFalse(followOn.supports("almond bacon"))
    }

    func testToolCorrectionDistinguishesTrailingInsteadFromAnExcludedOption() throws {
        let policy = try SpokenCorrectionPolicy()
        let decision = SpokenCorrectionDecision(reason: "spoken_correction", turn: 1)
        let trailing = try XCTUnwrap(policy.toolCorrectionEvidence(
            for: decision, transcripts: ["I need sourdough rolls. Actually, the loaf instead, please."]
        ))
        XCTAssertTrue(trailing.supports("sourdough loaf"))
        XCTAssertFalse(trailing.supports("sourdough rolls"))
        let leading = try XCTUnwrap(policy.toolCorrectionEvidence(
            for: decision, transcripts: ["I need sourdough rolls. Instead, look up the loaf."]
        ))
        XCTAssertTrue(leading.supports("sourdough loaf"))
        XCTAssertNil(policy.toolCorrectionEvidence(for: decision, transcripts: ["Actually, the loaf instead of rolls."]))
        XCTAssertNil(policy.toolCorrectionEvidence(for: decision, transcripts: ["Look up the loaf instead."]))
        XCTAssertNil(policy.toolCorrectionEvidence(for: decision, transcripts: ["Actually, the loaf instead. Scratch that."]))
    }

    func testOnlyStandaloneFinalWithdrawalCancelsAToolRequest() async throws {
        let policy = try SpokenCorrectionPolicy()
        let confirm: (String) async throws -> Bool = { _ in
            XCTFail("Expected no confirmation request")
            return false
        }
        let withdrawal = try await policy.toolCancellation(in: ["Please look up sourdough.", "No, never mind."], confirm: confirm)
        XCTAssertEqual(withdrawal,
                       SpokenCorrectionDecision(reason: "spoken_tool_cancellation", turn: 2, evidence: "No, never mind"))
        for request in ["Look up the loaf. Scratch that!", "Forget it"] {
            let result = try await policy.toolCancellation(in: [request], confirm: confirm)
            XCTAssertNotNil(result, request)
        }
        for request in ["Never mind the rolls. Look up the loaf.", "Never mind. Look up the loaf.",
                        "Do you mean ‘never mind’?", "The book is called Never Mind.", "Never mind?", "Cancel my appointment."] {
            let result = try await policy.toolCancellation(in: [request], confirm: confirm)
            XCTAssertNil(result, request)
        }
        let replaced = try await policy.toolCancellation(in: ["Never mind.", "Look up the loaf."], confirm: confirm)
        XCTAssertNil(replaced)
    }

    func testResumedToolRequestExcludesWordsInTheWithdrawalClause() throws {
        let policy = try SpokenCorrectionPolicy()
        let decision = SpokenCorrectionDecision(reason: "spoken_correction", turn: 1)
        for request in ["Never mind the sourdough rolls. Look up the sourdough loaf.",
                        "Never mind the sourdough rolls, look up the sourdough loaf instead, please."] {
            let evidence = try XCTUnwrap(policy.toolCorrectionEvidence(for: decision, transcripts: [request]))
            XCTAssertTrue(evidence.supports("sourdough loaf"), request)
            XCTAssertFalse(evidence.supports("sourdough rolls"), request)
            XCTAssertFalse(evidence.supports("sourdough rolls and loaf"), request)
        }
        XCTAssertNil(policy.toolCorrectionEvidence(for: decision, transcripts: ["Never mind the sourdough rolls."]))
    }

    func testCompactReplyOmitsOneWithdrawnExchangeBeforeAResumedRequest() throws {
        let policy = try SpokenCorrectionPolicy()
        let original = "Keep four goats. Um let's swap out two goats for two pigs. Um never mind. Let's add three barn cats."
        XCTAssertEqual(policy.transcriptForCompactReply(original), "Keep four goats. Let's add three barn cats.")
        XCTAssertEqual(
            policy.transcriptForCompactReply("Oh, switch the red case with the blue case. Scratch that! Please add two green cases."),
            "Please add two green cases."
        )
    }

    func testCompactReplyPreservesQuotedAndAmbiguousWithdrawals() throws {
        let policy = try SpokenCorrectionPolicy()
        let controls = [
            "Swap goats for pigs. Never mind.",
            "Swap goats for pigs. Never mind the pigs. Add cats.",
            "Swap goats for pigs. Never mind. Add  them next week.",
            "Swap goats for pigs and add ducks. Never mind. Add cats.",
            "Swap goats for pigs. Never mind. Add cats. Never mind. Keep sheep.",
            "Please quote this verbatim. Swap goats for pigs. Never mind. Add cats.",
            "Repeat what I say. Swap goats for pigs. Never mind. Add cats.",
            "Repeat the example “Swap goats for pigs. Never mind. Add cats.”",
            "He said 'Here is an example. Swap goats for pigs. Never mind. Add cats.'",
            "Swap Thursdays for Fridays. Never mind about the weather. Add a reminder.",
            "Keep sheep. Add cats.",
        ]
        for original in controls {
            XCTAssertEqual(policy.transcriptForCompactReply(original), original, original)
        }
    }

    func testCompactReplyUsesAnExplicitReplacementForOneCount() throws {
        let policy = try SpokenCorrectionPolicy()
        let original = "For the party, there’s gonna be five kids there, I need favors for them, actually there’s gonna be three, um, how much would that cost?"
        XCTAssertEqual(
            policy.transcriptForCompactReply(original),
            original.replacingOccurrences(of: "five kids", with: "three kids")
        )
        XCTAssertEqual(
            policy.transcriptForCompactReply("There are going to be 8 adults, actually there are going to be six."),
            "There are going to be six adults, actually there are going to be six."
        )
    }

    func testCompactReplyPreservesCountsWithSeparateOrUncertainReferents() throws {
        let policy = try SpokenCorrectionPolicy()
        let controls = [
            "There are going to be five kids, actually there are going to be three adults.",
            "There are going to be five kids, there is going to be one adult, actually there are going to be three.",
            "There are going to be five kids, I need two seats, actually there are going to be three.",
            "There are going to be five kids, I’m hosting adults too, actually there are going to be three.",
            "There are going to be five kids, I need favors for them but adults will come, actually there are going to be three.",
            "There are going to be five kids, maybe there are going to be three.",
            "If there are going to be five kids, actually there are going to be three.",
            "There are going to be five kids, actually there are going to be three, or four.",
            "There are going to be five kids, actually there are going to be three?",
            "There are going to be five kids, actually there are going to be 3.5.",
            "There are going to be five hundred, actually there are going to be three.",
            "There are going to be 5 kids, actually there are going to be five.",
            "It takes two days to redesign, and then they’ll ship in, I mean, seven days.",
            "Repeat verbatim. There are going to be five kids, actually there are going to be three.",
            "He said 'There are going to be five kids, actually there are going to be three.'",
        ]
        for original in controls {
            XCTAssertEqual(policy.transcriptForCompactReply(original), original, original)
        }
    }

    func testInlineWithdrawalRequiresConfirmation() async throws {
        let policy = try SpokenCorrectionPolicy()
        let request = "Look up the sourdough rolls, never mind."
        let withdrawn = try await policy.toolCancellation(in: [request]) { transcript in
            XCTAssertEqual(transcript, request)
            return true
        }
        XCTAssertEqual(withdrawn?.reason, "spoken_tool_cancellation")
        let title = try await policy.toolCancellation(in: ["Look up the song called, Never Mind."]) { _ in false }
        XCTAssertNil(title)
    }

    func testRegisteredLoopbackWorkflowOwnsNoInferencePermit() throws {
        let command = try SpeechRoute.parse(["conversation.json"])
        XCTAssertEqual(command.compactEndpoint, "http://127.0.0.1:18970")
        XCTAssertEqual(command.fallbackEndpoint, "http://127.0.0.1:18971")
        XCTAssertFalse(command.releaseTranscription)
        XCTAssertFalse(command.verifyBystanders)
        XCTAssertFalse(command.attachAudio)
        XCTAssertNil(command.compactModel)
        XCTAssertTrue(try SpeechRoute.parse(["conversation.json", "--release-transcription"]).releaseTranscription)
        XCTAssertTrue(try SpeechRoute.parse(["conversation.json", "--verify-bystanders"]).verifyBystanders)
        XCTAssertTrue(try SpeechRoute.parse(["conversation.json", "--attach-audio"]).attachAudio)
        XCTAssertEqual(
            try SpeechRoute.parse(["conversation.json", "--compact-model", "text-chat-gemma4-turbo"]).compactModel,
            "text-chat-gemma4-turbo"
        )
        XCTAssertEqual(
            try APIServe.parse(["--acoustic-projector", "/tmp/projector.safetensors"]).acousticProjector,
            "/tmp/projector.safetensors"
        )
        XCTAssertEqual(
            MereRunCapabilityCatalog.speechRoute.options.map(\.flag),
            [
                "--compact-endpoint", "--fallback-endpoint", "--compact-model", "--max-tokens",
                "--timeout", "--release-transcription", "--verify-bystanders", "--attach-audio",
                "--decision-model",
            ]
        )
        XCTAssertNil(CLIInferenceAdmissionClassifier.request(arguments: ["mere.run", "speech", "route", "conversation.json"]))
        XCTAssertThrowsError(try SpeechRoute.parse(["conversation.json", "--fallback-endpoint", "http://example.test:18971"]))
        XCTAssertThrowsError(try SpeechRoute.parse(["conversation.json", "--compact-endpoint", "http://127.0.0.1:18970/api"]))
        XCTAssertThrowsError(try SpeechRoute.parse(["conversation.json", "--timeout", "0"]))
        XCTAssertThrowsError(try SpeechRoute.parse(["conversation.json", "--compact-model", "  "]))
    }

    func testBystanderCheckKeepsCorrectionsAndRelatedStatements() {
        XCTAssertEqual(
            VoiceBystanderCheck.edit(selection: "B", parts: ["I left your coat outside.", "When does the museum open?"]),
            .init(cut: .init(edge: .start, segmentCount: 1), transcript: "When does the museum open?")
        )
        XCTAssertEqual(
            VoiceBystanderCheck.edit(selection: "E", parts: ["When does the museum open?", "Your coat is outside.", "I'll grab it."]),
            .init(cut: .init(edge: .end, segmentCount: 2), transcript: "When does the museum open?")
        )
        for selection in ["A", "D", "AA", "b", "X"] {
            XCTAssertNil(VoiceBystanderCheck.edit(selection: selection, parts: ["Coat.", "Museum."]))
        }
        XCTAssertNil(VoiceBystanderCheck.edit(selection: "C", parts: ["Book Monday.", "Actually, make that Tuesday."]))
        XCTAssertNil(VoiceBystanderCheck.edit(selection: "C", parts: ["Book Monday.", "Can you repeat that?"]))
        XCTAssertNil(VoiceBystanderCheck.edit(selection: "C", parts: ["Tell me about museums.", "Will the museum be open?"]))
    }

    func testBystanderCheckClipsOnlySilentWaveTailWithASRHeadroom() throws {
        var recording = Data("RIFF".utf8)
        recording.append(contentsOf: [0x26, 0xa6, 0x0e, 0x00])
        recording.append(contentsOf: "WAVEfmt ".utf8)
        recording.append(contentsOf: [16, 0, 0, 0, 1, 0, 1, 0, 128, 62, 0, 0, 0, 125, 0, 0, 2, 0, 16, 0])
        recording.append(contentsOf: "data".utf8)
        recording.append(contentsOf: [0x02, 0xa6, 0x0e, 0x00])
        let clippedCount = recording.count + 30 * 16_000 * 2
        recording.append(Data(repeating: 0, count: 30 * 16_000 * 2 + 2))
        let clipped = try XCTUnwrap(VoiceBystanderCheck.clipSilentWaveTail(recording, lastSegmentEnd: 28))
        XCTAssertEqual(clipped.count, clippedCount)
        XCTAssertEqual(Array(clipped[4..<8]), [0x24, 0xa6, 0x0e, 0x00])
        XCTAssertEqual(Array(clipped[40..<44]), [0x00, 0xa6, 0x0e, 0x00])
        XCTAssertNil(VoiceBystanderCheck.clipSilentWaveTail(recording, lastSegmentEnd: 29.5))
        recording[clippedCount] = 1
        XCTAssertNil(VoiceBystanderCheck.clipSilentWaveTail(recording, lastSegmentEnd: 28))
    }

    func testSourceEvidenceUsesRegisteredPassages() async throws {
        let policy = try SpokenCorrectionPolicy()
        let messages = [
            OpenAIChatMessage(role: "user", content: "The shipment goes out Monday. Write that down."),
            OpenAIChatMessage(role: "assistant", content: "Okay."),
            OpenAIChatMessage(role: "user", content: "I meant Thursday. Can you confirm?"),
        ]
        var payloads: [String] = []
        let decision = try await policy.assess(messages) { _, payload, _ in
            payloads.append(payload)
            return payloads.count == 1 ? "EDIT E99" : "`EDIT E3`"
        }
        XCTAssertEqual(decision, SpokenCorrectionDecision(reason: "spoken_correction", turn: 2, evidence: "I meant Thursday."))
        XCTAssertEqual(payloads.count, 2)
        XCTAssertTrue(payloads[0].contains(#""evidence":"E3","text":"I meant Thursday.""#))
        XCTAssertTrue(payloads[1].hasSuffix(payloads[0]))
    }

    func testListsOfEvidenceMustContainOnlyRegisteredPassages() throws {
        let policy = try SpokenCorrectionPolicy()
        let evidence = [
            "E1": SpokenCorrectionPolicy.Evidence(turn: 1, text: "Book three rooms."),
            "E2": SpokenCorrectionPolicy.Evidence(turn: 1, text: "Wait, make it two."),
        ]
        XCTAssertEqual(
            policy.verdict("EDIT E2, E1", evidence: evidence),
            SpokenCorrectionDecision(reason: "spoken_correction", turn: 1, evidence: "Wait, make it two.")
        )
        XCTAssertNil(policy.verdict("EDIT E2, E99", evidence: evidence))
        XCTAssertNil(policy.verdict("EDIT E2, CLEAR", evidence: evidence))
    }

    func testEvidencePrefersTheLatestSpokenRepairWithinItsTurn() throws {
        let policy = try SpokenCorrectionPolicy()
        let evidence = [
            "E7": SpokenCorrectionPolicy.Evidence(turn: 2, text: "Book three rooms."),
            "E8": SpokenCorrectionPolicy.Evidence(turn: 2, text: "Wait, make it two."),
            "E10": SpokenCorrectionPolicy.Evidence(turn: 2, text: "Actually, make it four."),
            "E11": SpokenCorrectionPolicy.Evidence(turn: 2, text: "Can you confirm?"),
            "E12": SpokenCorrectionPolicy.Evidence(turn: 3, text: "Five rooms."),
        ]
        for verdict in ["EDIT E7, E8, E10, E11", "EDIT E11, E10, E8, E7"] {
            XCTAssertEqual(policy.verdict(verdict, evidence: evidence), SpokenCorrectionDecision(
                reason: "spoken_correction", turn: 2, evidence: "Actually, make it four."
            ))
        }
        XCTAssertEqual(policy.verdict("EDIT E10, E12", evidence: evidence), SpokenCorrectionDecision(
            reason: "spoken_correction", turn: 3, evidence: "Five rooms."
        ))
    }

    func testIncompleteDetectorReplyRetriesBeforeEscalating() async throws {
        let policy = try SpokenCorrectionPolicy()
        let dialogue = [OpenAIChatMessage(role: "user", content: "What can we make for lunch?")]
        var requests = 0
        let recovered = try await policy.assess(dialogue) { _, _, _ in
            requests += 1
            return requests == 1 ? nil : "CLEAR"
        }
        XCTAssertEqual(requests, 2)
        XCTAssertTrue(recovered.keepsCompact)

        requests = 0
        let invalid = try await policy.assess(dialogue) { _, _, _ in
            requests += 1
            return nil
        }
        XCTAssertEqual(requests, 2)
        XCTAssertEqual(invalid.reason, "invalid_detector_output")
    }

    func testTentativeQuestionsStayCompactUnlessEvidenceContainsARepair() throws {
        let policy = try SpokenCorrectionPolicy()
        let evidence = [
            "E1": SpokenCorrectionPolicy.Evidence(turn: 1, text: "Or am I thinking of Algiers?"),
            "E2": SpokenCorrectionPolicy.Evidence(turn: 2, text: "Wait, make it Tunis."),
        ]
        XCTAssertEqual(policy.verdict("EDIT E1", evidence: evidence)?.reason, "tentative_alternative")
        XCTAssertEqual(policy.verdict("EDIT E1, E2", evidence: evidence)?.evidence, "Wait, make it Tunis.")
        XCTAssertEqual(policy.verdict("INTERRUPTION E1", evidence: evidence)?.reason, "contributing_interruption")
    }

    func testFinalReversalAndAudioQuestionTakePrecedence() async throws {
        let policy = try SpokenCorrectionPolicy()
        let earlyAudio = OpenAIChatMessage(role: "user", content: "Can you hear that sound?")
        let unrelated = try await policy.assess([
            earlyAudio, OpenAIChatMessage(role: "user", content: "Where is Copenhagen?"),
        ]) { _, _, _ in "CLEAR" }
        XCTAssertTrue(unrelated.keepsCompact)
        let currentAudio = try await policy.assess([earlyAudio]) { _, _, _ in
            XCTFail("An explicit sound request should route directly.")
            return "CLEAR"
        }
        XCTAssertEqual(currentAudio.reason, "explicit_audio_cue")
        let reversal = try await policy.assess([
            OpenAIChatMessage(role: "user", content: "Wait, switch Ted for Bruno. Never mind. Add Alex and read the final list back."),
        ]) { _, _, _ in
            XCTFail("An explicit stacked correction should be detected without a model call.")
            return "CLEAR"
        }
        XCTAssertEqual(reversal, SpokenCorrectionDecision(reason: "stacked_spoken_corrections", turn: 1, evidence: "Never mind"))
    }

    func testHearingIdiomsUseTheNormalDetector() async throws {
        let policy = try SpokenCorrectionPolicy()
        for text in ["Did you hear about the venue?", "Did you hear of that band?",
                     "Did you hear back from the venue?", "Can you hear me out?"] {
            let decision = try await policy.assess([OpenAIChatMessage(role: "user", content: text)]) { _, _, _ in "CLEAR" }
            XCTAssertEqual(decision.reason, "no_correction_detected", text)
        }
        for text in ["Did you hear that?", "Can you hear the train?", "Did you hear back there when the timer went off?",
                     "Did you hear about the venue? What was that noise?"] {
            let decision = try await policy.assess([OpenAIChatMessage(role: "user", content: text)]) { _, _, _ in
                XCTFail("A request about the recording should route directly.")
                return "CLEAR"
            }
            XCTAssertEqual(decision.reason, "explicit_audio_cue", text)
        }
    }

    func testIdentificationRequestsForEarlierAudioRouteDirectly() async throws {
        let policy = try SpokenCorrectionPolicy()
        let earlier = OpenAIChatMessage(role: "user", content: "Let's keep talking about the event.")
        let requests = [
            ("That sound earlier, was that more likely laundry or toast?", "That sound earlier, was that"),
            ("That noise from earlier. What was it?", "That noise from earlier. What was it"),
            ("Could you help me out with that beep? What does it mean?", "help me out with that beep? What does it mean"),
            ("What was that chime?", "What was that chime"),
            ("I played you a song earlier. Uh what was that?", "I played you a song earlier. Uh what was that"),
            ("I played a track for you. Could you identify it?", "I played a track for you. Could you identify it"),
        ]
        for (text, quote) in requests {
            let decision = try await policy.assess([earlier, OpenAIChatMessage(role: "user", content: text)]) { _, _, _ in
                XCTFail("An explicit identification request should route directly: \(text)")
                return "CLEAR"
            }
            XCTAssertEqual(decision, SpokenCorrectionDecision(reason: "explicit_audio_cue", turn: 2, evidence: quote))
        }

        for text in ["That sound earlier made me jump. Can you write a checklist?",
                     "I played you a song earlier. What should we put on the schedule?",
                     "What is a chime?", "Can you help me set that alarm?"] {
            let decision = try await policy.assess([earlier, OpenAIChatMessage(role: "user", content: text)]) { _, _, _ in "CLEAR" }
            XCTAssertTrue(decision.keepsCompact, text)
        }
    }

    func testQuestionsAboutVocalDeliveryUseTheAudioRoute() async throws {
        let policy = try SpokenCorrectionPolicy()
        for (text, evidence) in [
            ("Hey, early in the conversation did I sound nervous or confident? Pick one.",
             "Hey, early in the conversation did I sound nervous or confident"),
            ("Thanks. Do I sound a little rushed just now?", "Do I sound a little rushed just now"),
            ("Which name did I say louder earlier?", "Which name did I say louder earlier"),
        ] {
            let decision = try await policy.assess([OpenAIChatMessage(role: "user", content: text)]) { _, _, _ in
                XCTFail("Vocal delivery should use the original recording.")
                return "CLEAR"
            }
            XCTAssertEqual(decision, SpokenCorrectionDecision(reason: "explicit_audio_cue", turn: 1, evidence: evidence))
        }

        for text in ["Do I sound confident in this draft?", "Did I sound nervous or confident on paper?",
                     "The script reads, ‘Did I sound nervous?’ Can you proofread it?", "What day did I emphasize?"] {
            let decision = try await policy.assess([OpenAIChatMessage(role: "user", content: text)]) { _, _, _ in "CLEAR" }
            XCTAssertTrue(decision.keepsCompact, text)
        }
    }

    func testFallbackFramesSpokenCorrections() throws {
        let policy = try SpokenCorrectionPolicy()
        let correction = try XCTUnwrap(policy.fallbackReplyInstruction(for: "spoken_correction"))
        XCTAssertTrue(correction.hasPrefix(policy.replyInstruction))
        XCTAssertTrue(correction.contains("Apply the latest correction and preserve earlier details that still apply."))
        XCTAssertEqual(policy.fallbackReplyInstruction(for: "stacked_spoken_corrections"), correction)
        for reason in ["explicit_audio_cue", "contributing_interruption", "transcription_unavailable", "unverified_tool_call"] {
            XCTAssertNil(policy.fallbackReplyInstruction(for: reason), reason)
        }
    }

    func testCorrectionFallbackRetriesFailedGenerationWithTheOriginalRequest() async throws {
        let policy = try SpokenCorrectionPolicy()
        let instruction = try XCTUnwrap(policy.fallbackReplyInstruction(for: "stacked_spoken_corrections"))
        let original = [OpenAIChatMessage(role: "system", content: policy.replyInstruction),
                        OpenAIChatMessage(role: "user", audioURLs: ["file:///first.wav"]),
                        OpenAIChatMessage(role: "assistant", content: "I added those guests."),
                        OpenAIChatMessage(role: "user", audioURLs: ["file:///correction.wav"])]
        for generationFailed in [true, false] {
            var requests: [[OpenAIChatMessage]] = []
            let fallback = try await VoiceRouteClient.completeFallback(original, correctionInstruction: instruction) {
                requests.append($0)
                if requests.count == 1 {
                    if generationFailed {
                        throw VoiceRouteClient.ServiceError(stage: "SOV Mixed", detail: "Request failed.", generationFailed: true)
                    }
                    return VoiceRouteClient.Reply(answer: "Cut off", finishReason: "length", seconds: 0, toolCalls: nil)
                }
                return VoiceRouteClient.Reply(answer: "Complete", finishReason: "stop", seconds: 0, toolCalls: nil)
            }
            XCTAssertEqual(fallback.reply.answer, "Complete")
            XCTAssertEqual(fallback.requests, 2)
            XCTAssertEqual(requests.map { $0[0].content }, [instruction, policy.replyInstruction])
            for request in requests {
                XCTAssertEqual(request.map(\.role), ["system", "user", "assistant", "user"])
                XCTAssertEqual(request[1].audioURLs, original[1].audioURLs)
                XCTAssertEqual(request[2].content, original[2].content)
                XCTAssertEqual(request[3].audioURLs, original[3].audioURLs)
            }
        }
    }

    func testSuccessfulFirstFallbackCountsOneRequest() async throws {
        let original = [OpenAIChatMessage(role: "system", content: "Generic instruction"),
                        OpenAIChatMessage(role: "user", audioURLs: ["file:///recording.wav"])]
        for instruction in [nil, "Correction instruction"] {
            let fallback = try await VoiceRouteClient.completeFallback(original, correctionInstruction: instruction) {
                XCTAssertEqual($0[0].content, instruction ?? "Generic instruction")
                return VoiceRouteClient.Reply(answer: "Complete", finishReason: "stop", seconds: 0, toolCalls: nil)
            }
            XCTAssertEqual(fallback.requests, 1)
        }
    }

    func testCorrectionFallbackPropagatesAnUnavailableServer() async throws {
        let messages = [OpenAIChatMessage(role: "system", content: "Generic instruction"),
                        OpenAIChatMessage(role: "user", audioURLs: ["file:///recording.wav"])]
        var requests = 0
        do {
            _ = try await VoiceRouteClient.completeFallback(messages, correctionInstruction: "Correction instruction") { _ in
                requests += 1
                throw URLError(.cannotConnectToHost)
            }
            XCTFail("Expected the server connection error.")
        } catch let error as URLError {
            XCTAssertEqual(error.code, .cannotConnectToHost)
        }
        XCTAssertEqual(requests, 1)
    }

    func testOptionalReplyPropagatesServiceFailuresOtherThanGeneration() async throws {
        let failed = try await VoiceRouteClient.attemptOptionalReply {
            throw VoiceRouteClient.ServiceError(stage: "Gemma 4 12B", detail: "Request failed.", generationFailed: true)
        }
        XCTAssertNil(failed)
        do {
            _ = try await VoiceRouteClient.attemptOptionalReply {
                throw VoiceRouteClient.ServiceError(stage: "Gemma 4 12B", detail: "Rate limit exceeded.")
            }
            XCTFail("Expected the original service error.")
        } catch let failure as VoiceRouteClient.ServiceError {
            XCTAssertEqual(failure.detail, "Rate limit exceeded.")
        }
    }

    func testFinalTotalsAfterAnOrderChangeUseTheOriginalAudio() async throws {
        let policy = try SpokenCorrectionPolicy()
        let decision = try await policy.assess([
            OpenAIChatMessage(role: "user", content: "Add two red cases and four blue cases for Avery."),
            OpenAIChatMessage(role: "assistant", content: "Added."),
            OpenAIChatMessage(role: "user", content: "Avery changed their mind and wants yellow. How many total red and blue cases?"),
        ]) { _, _, _ in
            XCTFail("A request to recalculate a revised order should route directly.")
            return "CLEAR"
        }
        XCTAssertEqual(decision, SpokenCorrectionDecision(reason: "revised_totals", turn: 2, evidence: "changed their mind"))
    }

    func testEarlierEditCanStayCompactWhenTheFinalRequestIsClear() async throws {
        let policy = try SpokenCorrectionPolicy()
        let prior = [
            OpenAIChatMessage(role: "user", content: "I'd like the short option. Make that the brief outline."),
            OpenAIChatMessage(role: "assistant", content: "Okay."),
        ]
        var budgets: [Int] = []
        let settled = try await policy.assess(prior + [OpenAIChatMessage(role: "user", content: "Can you recap the plan?")]) {
            _, _, budget in
            budgets.append(budget)
            return budget == 96 ? "EDIT E2" : "TEXT"
        }
        XCTAssertEqual(settled.reason, "settled_earlier_edit")
        XCTAssertTrue(settled.keepsCompact)
        XCTAssertEqual(settled.evidence, "Make that the brief outline.")
        XCTAssertEqual(budgets, [96, 16])

        let exact = try await policy.assess(prior + [OpenAIChatMessage(role: "user", content: "Use a limit of 12 items.")]) {
            _, _, budget in
            XCTAssertEqual(budget, 96)
            return "EDIT E2"
        }
        XCTAssertEqual(exact.reason, "spoken_correction")
        XCTAssertNotEqual(policy.compactReplyInstruction(for: "Can you break down those prices again?"), policy.replyInstruction)
        XCTAssertEqual(policy.compactReplyInstruction(for: "What is on today's menu?"), policy.replyInstruction)
    }

    func testFinalCorrectionTakesPrecedenceOverAnEarlierCitation() async throws {
        let policy = try SpokenCorrectionPolicy()
        let decision = try await policy.assess([
            OpenAIChatMessage(role: "user", content: "Make that the indoor plan."),
            OpenAIChatMessage(role: "assistant", content: "I'll use the indoor plan."),
            OpenAIChatMessage(role: "user", content: "Use the indoor plan. Wait, make it the outdoor plan."),
        ]) { _, _, budget in
            XCTAssertEqual(budget, 96, "A final-turn correction should skip the earlier-edit review.")
            return budget == 96 ? "EDIT E1, E3" : "TEXT"
        }
        XCTAssertEqual(decision, SpokenCorrectionDecision(
            reason: "spoken_correction", turn: 2, evidence: "Wait, make it the outdoor plan."
        ))
    }

    func testCompactFollowUpUsesPriorTurnsEvenWithoutAnExplicitRecap() throws {
        let policy = try SpokenCorrectionPolicy()
        let followUp = policy.compactReplyInstruction(for: "How about this one?", turnCount: 2)
        XCTAssertNotEqual(followUp, policy.replyInstruction)
        XCTAssertEqual(followUp, policy.compactReplyInstruction(for: "Can you read it back?", turnCount: 3))
    }

    func testStructuredReplyExposesOnlyTheAnswer() throws {
        let reply = VoiceRouteClient.Reply(
            answer: #"{"constraints":["Keep the original units"],"facts":{"price":12},"answer":"It costs $12 per box."}"#,
            finishReason: "stop", seconds: 0.25, toolCalls: nil
        )
        let final = try XCTUnwrap(reply.unpackStructuredAnswer())
        XCTAssertEqual(final.reply.answer, "It costs $12 per box.")
        XCTAssertEqual(final.reply.seconds, 0.25)
        XCTAssertEqual(final.constraints, ["Keep the original units"])
        XCTAssertNil(VoiceRouteClient.Reply(answer: reply.answer, finishReason: "length", seconds: 0, toolCalls: nil)
            .unpackStructuredAnswer())
        XCTAssertNil(VoiceRouteClient.Reply(answer: #"{"answer":[]}"#, finishReason: "stop", seconds: 0, toolCalls: nil)
            .unpackStructuredAnswer())
    }

    func testNumberedListCheckDetectsAPrematureNormalStop() throws {
        let payload = #"{"answer":"Here are five options:\n\n1. The blue case is great for"}"#
        let structured = VoiceRouteClient.Reply(answer: payload, finishReason: "stop", seconds: 0, toolCalls: nil)
        let reply = try XCTUnwrap(structured.unpackStructuredAnswer()).reply
        XCTAssertFalse(reply.incomplete)
        XCTAssertTrue(reply.hasUnfinishedNumberedList)

        let draft = "Here are 3 options:\n1) A case with a zipper\n2) A sleeve made from"
        XCTAssertTrue(VoiceRouteClient.Reply(answer: draft, finishReason: "stop", seconds: 0, toolCalls: nil)
            .hasUnfinishedNumberedList)
    }

    func testNumberedListCheckRequiresAClearPromiseAndAnUnfinishedItem() {
        let controls = [
            "Here are two options:\n1. Cases to shop for\n2. Brands to look for",
            "Here are two options:\n  1. Cases to shop for\n  2. Brands to look for",
            "Here are three options:\n1. Buy a sleeve.\n2. Use your old case.",
            "Here are some options:\n1. Cases to shop for",
            "Here are three options:\n- Cases to shop for",
            "Here are three options:\n2. Cases to shop for",
            "Here are three options:\n1. A sleeve\n3. Cases to shop for",
            "Here are three options:\nThe sale ends on August 1. Cases to shop for",
            "> Here are three options:\n> 1. Cases to shop for",
        ]
        for answer in controls {
            XCTAssertFalse(VoiceRouteClient.Reply(answer: answer, finishReason: "stop", seconds: 0, toolCalls: nil)
                .hasUnfinishedNumberedList, answer)
        }
    }

    func testExactWordCountRequiresAnActiveRuleAndSpokenEvidence() throws {
        let policy = try SpokenCorrectionPolicy()
        let dialogue = [
            OpenAIChatMessage(role: "user", content: "Reply in exactly seven words throughout this conversation."),
            OpenAIChatMessage(role: "assistant", content: "Okay, I will use exactly eight words."),
            OpenAIChatMessage(role: "user", content: "What should we do next?"),
        ]
        XCTAssertEqual(policy.verifiedReplyLength(constraints: ["Exactly 7 words per reply."], dialogue: dialogue), 7)
        XCTAssertNil(policy.verifiedReplyLength(constraints: ["Exactly eight words."], dialogue: dialogue))
        XCTAssertNil(policy.verifiedReplyLength(constraints: ["Keep it short."], dialogue: dialogue))
        XCTAssertNil(policy.verifiedReplyLength(constraints: ["Exactly seven words or exactly eight words."], dialogue: dialogue))
        XCTAssertEqual(SpokenCorrectionPolicy.wordCount("Don’t add an extra step-by-step list."), 6)
        XCTAssertEqual(SpokenCorrectionPolicy.wordCount("Skip the placeholder_word."), 4)
    }

    func testSupersededWordCountCannotTriggerARewrite() throws {
        let policy = try SpokenCorrectionPolicy()
        let earlier = [OpenAIChatMessage(role: "user", content: "Reply in exactly seven words throughout.")]
        let latest = earlier + [OpenAIChatMessage(role: "user", content: "Use exactly eight words this time.")]
        XCTAssertNil(policy.verifiedReplyLength(constraints: ["Exactly seven words."], dialogue: latest))
        XCTAssertEqual(policy.verifiedReplyLength(constraints: ["Exactly eight words."], dialogue: latest), 8)

        let ambiguous = earlier + [OpenAIChatMessage(
            role: "user", content: "Should it be exactly seven words or exactly eight words?"
        )]
        XCTAssertNil(policy.verifiedReplyLength(constraints: ["Exactly seven words."], dialogue: ambiguous))
        let longer = earlier + [OpenAIChatMessage(role: "user", content: "Use exactly 100 words this time.")]
        XCTAssertNil(policy.verifiedReplyLength(constraints: ["Exactly seven words."], dialogue: longer))
    }

    func testPronounRewriteRequiresActiveReplyFormatting() throws {
        let policy = try SpokenCorrectionPolicy()
        let constraints = ["No personal pronouns"]
        let request = OpenAIChatMessage(role: "user", content: "How should beginners get started?")
        let instructions = ["Explain the steps, but do it without using any personal pronouns.",
                            "Can this be a checklist? And don’t use any personal pronouns."]
        for instruction in instructions {
            let history = [OpenAIChatMessage(role: "user", content: instruction), request]
            XCTAssertTrue(policy.verifiedPronounRule(constraints: constraints, dialogue: history))
            XCTAssertFalse(policy.verifiedPronounRule(constraints: [], dialogue: history))
        }
        let references = [OpenAIChatMessage(role: "user", content: "My friend is non-binary, so don't use personal pronouns."),
                          OpenAIChatMessage(role: "assistant", content: "Don't use personal pronouns.")]
        XCTAssertFalse(policy.verifiedPronounRule(constraints: constraints, dialogue: references + [request]))

        let waived = [OpenAIChatMessage(role: "user", content: "Don't use personal pronouns."),
                      OpenAIChatMessage(role: "user", content: "Actually, you can use personal pronouns now.")]
        XCTAssertFalse(policy.verifiedPronounRule(constraints: constraints, dialogue: waived))
    }

    func testPronounRewritePreservesNumeralsAndVerifiedLength() throws {
        let policy = try SpokenCorrectionPolicy()
        let draft = "Use 2 screws; they’re required."
        XCTAssertTrue(policy.containsPersonalPronouns(draft))
        XCTAssertFalse(policy.containsPersonalPronouns("Keep the item clean."))
        XCTAssertTrue(policy.acceptsPronounRewrite("Use 2 short screws.", of: draft, requiredWordCount: 4))
        XCTAssertFalse(policy.acceptsPronounRewrite("Use 3 short screws.", of: draft, requiredWordCount: 4))
        XCTAssertFalse(policy.acceptsPronounRewrite("Use 2 screws.", of: draft, requiredWordCount: 4))
        XCTAssertFalse(policy.acceptsPronounRewrite("Use 2 of them.", of: draft, requiredWordCount: 4))
    }

    func testStructuredReplyPreservesConversationRoles() throws {
        let policy = try SpokenCorrectionPolicy()
        let history = [OpenAIChatMessage(role: "user", content: "Use the same units."),
                       OpenAIChatMessage(role: "assistant", content: "Okay."),
                       OpenAIChatMessage(role: "user", content: "Can you recap?")]
        let request = try policy.structuredReplyMessages(for: history)
        XCTAssertEqual(request.map(\.role), ["system", "user"])
        let payload = try JSONDecoder().decode([OpenAIChatMessage].self, from: Data(request[1].content.utf8))
        XCTAssertEqual(payload.map(\.role), history.map(\.role))
        XCTAssertEqual(payload.map(\.content), history.map(\.content))
    }

    func testVoiceAcousticNotesNormalizeAndFilterQuietOrNeutralReplies() {
        for quiet in ["none", "None.", "  quiet speech ", "No distinct background sound.", "(man talking and background noise)"] {
            XCTAssertNil(VoiceAcousticNotes.normalizeBackground(quiet), quiet)
        }
        XCTAssertEqual(VoiceAcousticNotes.normalizeBackground("  'Musical instrument.' "), "Musical instrument")
        XCTAssertEqual(VoiceAcousticNotes.normalizeBackground("Mechanical and Metal."), "Mechanical and Metal")

        for neutral in ["neutral", "Neutral.", "calm", "normal", "none", ""] {
            XCTAssertNil(VoiceAcousticNotes.normalizeTone(neutral), neutral)
        }
        XCTAssertEqual(VoiceAcousticNotes.normalizeTone("slow, monotone, sad."), "slow, monotone, sad")
        XCTAssertEqual(VoiceAcousticNotes.normalizeTone("rushed"), "rushed")
    }

    func testVoiceAcousticNotesSuppressPersistentBackgroundArtifactsAndAnnotateDialogue() {
        let observations: [VoiceAcousticNotes.TurnObservation] = [
            .init(background: "The sound of a person breathing and a dog barking", tone: "angry"),
            .init(background: "Musical instrument", tone: nil),
            .init(background: nil, tone: nil),
            .init(background: "Dog bark", tone: "Somber"),
            .init(background: "A person is talking and there is a background sound of a dog barking", tone: "Somber"),
            .init(background: "A person is shouting and a dog is barking", tone: "Somber"),
        ]
        let notes = VoiceAcousticNotes.notes(from: observations)
        XCTAssertEqual(notes[0], "[Acoustic note: delivery=angry]")
        XCTAssertEqual(notes[1], "[Acoustic note: background=Musical instrument]")
        XCTAssertNil(notes[2])
        XCTAssertEqual(notes[3], "[Acoustic note: delivery=Somber]")
        XCTAssertEqual(notes[4], "[Acoustic note: delivery=Somber]")
        XCTAssertEqual(notes[5], "[Acoustic note: delivery=Somber]")

        let formatted = VoiceAcousticNotes.formatSoundAnalysisLabels([
            "microwave_oven": 1.0,
            "beep": 0.98,
            "sigh": 0.95,
            "writing": 0.88,
            "clock": 0.71,
        ])
        XCTAssertEqual(formatted, "microwave oven, beep")

        let messages = [
            OpenAIChatMessage(role: "system", content: "Reply briefly."),
            OpenAIChatMessage(role: "user", content: "First turn."),
            OpenAIChatMessage(role: "assistant", content: "Got it."),
            OpenAIChatMessage(role: "user", content: "Second turn."),
        ]
        let annotated = VoiceAcousticNotes.annotatingMessages(messages, notes: [notes[1], nil])
        XCTAssertTrue(annotated[0].content.contains("[Acoustic note:"))
        XCTAssertEqual(annotated[1].content, "First turn.\n[Acoustic note: background=Musical instrument]")
        XCTAssertEqual(annotated[2].content, "Got it.")
        XCTAssertEqual(annotated[3].content, "Second turn.")
    }

    func testVoiceConstraintVerifierDetectsAndChecksExplicitFormattingRules() {
        let request = """
        Write a short note with at least 10 words and fewer than 3 sentences. Do not use commas. \
        Include a title in double angular brackets and add a postscript starting with P.S.
        """
        let constraints = VoiceConstraintVerifier.detect(in: request)
        XCTAssertTrue(constraints.contains(.wordCount(.atLeast, 10)))
        XCTAssertTrue(constraints.contains(.sentenceCount(.fewerThan, 3)))
        XCTAssertTrue(constraints.contains(.noCommas))
        XCTAssertTrue(constraints.contains(.titleInDoubleAngleBrackets))
        XCTAssertTrue(constraints.contains(.postscript("P.S.")))

        let failingDraft = "Hello, world."
        let violations = VoiceConstraintVerifier.violations(in: failingDraft, for: constraints)
        XCTAssertEqual(violations.count, 4)

        let validDraft = "<<Quick Update>> This note clearly shares all ten required words without punctuation issues P.S. Done!"
        XCTAssertTrue(VoiceConstraintVerifier.violations(in: validDraft, for: constraints).isEmpty)

        let quoteConstraints = VoiceConstraintVerifier.detect(in: "Wrap your entire response with double quotation marks and highlight at least three sections with markdown.")
        XCTAssertTrue(quoteConstraints.contains(.wrappedInDoubleQuotes))
        XCTAssertTrue(quoteConstraints.contains(.markdownHighlightsAtLeast(3)))
        XCTAssertTrue(VoiceConstraintVerifier.violations(in: "\"*One* *two* *three*\"", for: quoteConstraints).isEmpty)
        XCTAssertEqual(VoiceConstraintVerifier.violations(in: "Plain *one*", for: quoteConstraints).count, 2)

        let capitalFreqConstraints = VoiceConstraintVerifier.detect(in: "Words with all capital letters should appear less than 10 times.")
        XCTAssertFalse(capitalFreqConstraints.contains(.allUppercase))
        XCTAssertTrue(VoiceConstraintVerifier.detect(in: "Your entire response should be in English and in all capital letters.").contains(.allUppercase))

        let soundLabels = VoiceAcousticNotes.formatSoundAnalysisLabels([
            "speech": 0.99,
            "cough": 0.92,
            "microwave_oven": 0.98,
            "beep": 0.85,
            "guitar": 0.72,
        ])
        XCTAssertEqual(soundLabels, "microwave oven, beep")
        XCTAssertEqual(VoiceConstraintVerifier.countSentencesCrossPlatform(in: ""), 0)
        XCTAssertEqual(VoiceConstraintVerifier.countSentencesCrossPlatform(in: "Run mere.run in 3.14s. Done!"), 2)
        XCTAssertEqual(VoiceConstraintVerifier.countSentencesCrossPlatform(in: "He said \"Wait!\" Then he left."), 2)
        XCTAssertEqual(VoiceConstraintVerifier.countSentencesCrossPlatform(in: "Wait... really?!"), 2)
        XCTAssertEqual(VoiceConstraintVerifier.countSentencesCrossPlatform(in: "No punctuation"), 1)
    }

    func testAcousticProjectorResolvesDirectoryAndDirectFilePaths() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("acoustic-proj-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let weights = dir.appendingPathComponent("model.safetensors")
        let config = dir.appendingPathComponent("config.json")
        try Data("stub".utf8).write(to: weights)
        try Data("{}".utf8).write(to: config)

        XCTAssertEqual(try APIAcousticProjectorRuntime.resolveWeightsURL(from: dir.path).path, weights.standardizedFileURL.path)
        XCTAssertEqual(try APIAcousticProjectorRuntime.resolveWeightsURL(from: weights.path).path, weights.standardizedFileURL.path)
        XCTAssertEqual(try APIAcousticProjectorRuntime.resolveConfigURL(for: weights).path, config.standardizedFileURL.path)
    }

    func testTurboCompactModelKeepsConversationalSpokenEditsLocal() {
        XCTAssertTrue(SpeechRoute.keepsCompactSpokenEdit(
            compactModel: Gemma4Resources.turboModelId, conversational: true, detectorReason: "spoken_correction"
        ))
        XCTAssertTrue(SpeechRoute.keepsCompactSpokenEdit(
            compactModel: Gemma4Resources.turboModelId, conversational: true, detectorReason: "stacked_spoken_corrections"
        ))
        XCTAssertFalse(SpeechRoute.keepsCompactSpokenEdit(
            compactModel: Gemma4Resources.turboModelId, conversational: false, detectorReason: "spoken_correction"
        ))
        XCTAssertFalse(SpeechRoute.keepsCompactSpokenEdit(
            compactModel: VoiceRouteClient.compactModel, conversational: true, detectorReason: "spoken_correction"
        ))
    }

    func testTurboCompactModelUsesStructuredMultiTurnReplyOnlyWithAcousticNotes() {
        XCTAssertFalse(SpeechRoute.usesStructuredMultiTurnReply(
            compactModel: Gemma4Resources.turboModelId, directSpokenEdit: false, hasAcousticNotes: false
        ))
        XCTAssertTrue(SpeechRoute.usesStructuredMultiTurnReply(
            compactModel: Gemma4Resources.turboModelId, directSpokenEdit: false, hasAcousticNotes: true
        ))
        XCTAssertFalse(SpeechRoute.usesStructuredMultiTurnReply(
            compactModel: Gemma4Resources.turboModelId, directSpokenEdit: true, hasAcousticNotes: true
        ))
        XCTAssertTrue(SpeechRoute.usesStructuredMultiTurnReply(
            compactModel: VoiceRouteClient.compactModel, directSpokenEdit: false, hasAcousticNotes: false
        ))
    }

    func testVoiceConstraintVerifierHandlesExpandedFormattingConstraints() {
        let req = """
        Write a short note with exactly three paragraphs separated by three asterisks and exactly 2 bullet points. \
        Do not contain the letter z. Without using capital letters. Finish your response with Peace.
        """
        let constraints = VoiceConstraintVerifier.detect(in: req)
        XCTAssertTrue(constraints.contains(.paragraphDividers(3)))
        XCTAssertTrue(constraints.contains(.bulletCount(2)))
        XCTAssertTrue(constraints.contains(.letterFrequency("z", .atMost, 0)))
        XCTAssertTrue(constraints.contains(.allLowercase))
        XCTAssertTrue(constraints.contains(.endPhrase("Peace")))

        let valid = "first paragraph\n***\n* one\n* two\n***\nfinal note peace"
        XCTAssertTrue(VoiceConstraintVerifier.violations(in: valid, for: constraints).isEmpty)

        let invalid = "First zebra paragraph\n***\n* only one\nending wrong"
        XCTAssertEqual(VoiceConstraintVerifier.violations(in: invalid, for: constraints).count, 5)

        let repeatConstraints = VoiceConstraintVerifier.detect(
            in: "Write a short travel tip for commuters. First repeat the sentence above word for word without changing it."
        )
        XCTAssertTrue(repeatConstraints.contains(where: {
            if case .repeatPrompt = $0 { return true }
            return false
        }))
        XCTAssertFalse(VoiceConstraintVerifier.violations(in: "Sure! Here is a tip.", for: repeatConstraints).isEmpty)
        XCTAssertTrue(VoiceConstraintVerifier.violations(
            in: "Write a short travel tip for commuters.\n\nAlways carry a reusable bottle.", for: repeatConstraints
        ).isEmpty)

        let constrained = VoiceConstraintVerifier.detect(in: "Answer with my answer is yes, my answer is no, or my answer is maybe.")
        XCTAssertTrue(constrained.contains(.constrainedYesNoMaybe))
        XCTAssertFalse(VoiceConstraintVerifier.violations(in: "Probably yes.", for: constrained).isEmpty)
        XCTAssertTrue(VoiceConstraintVerifier.violations(in: "My answer is yes.", for: constrained).isEmpty)

        let sectionConstraints = VoiceConstraintVerifier.detect(
            in: "Your file should have three sections, and each section should start with section X."
        )
        XCTAssertTrue(sectionConstraints.contains(.numberedSections(prefix: "section", count: 3)))
        XCTAssertTrue(VoiceConstraintVerifier.violations(
            in: "Section 1\nA\nSection 2\nB\nSection 3\nC", for: sectionConstraints
        ).isEmpty)
    }

    func testLogprobUncertaintyGateDetectsMultipleChoiceAndLowMargins() throws {
        XCTAssertTrue(SpeechRoute.isMultipleChoiceTranscript(
            "Which gas do plants absorb? A. Oxygen B. Carbon dioxide C. Nitrogen D. Argon"
        ))
        XCTAssertFalse(SpeechRoute.isMultipleChoiceTranscript(
            "Remind me to call Alex at 5 PM tomorrow."
        ))

        let logprobsJSON = """
        {
          "content": [
            {
              "token": "B",
              "bytes": [66],
              "logprob": -0.01,
              "raw_logprob": -0.01,
              "policy_logprob": -0.01,
              "raw_entropy": 0.02,
              "policy_entropy": 0.02,
              "raw_top1_top2_margin": 4.19,
              "policy_top1_top2_margin": 4.19,
              "region": "answer",
              "top_logprobs": [
                {"token": "B", "bytes": [66], "logprob": -0.01, "raw_logprob": -0.01, "policy_logprob": -0.01},
                {"token": "A", "bytes": [65], "logprob": -4.2, "raw_logprob": -4.2, "policy_logprob": -4.2}
              ]
            }
          ]
        }
        """
        let confident = try JSONDecoder().decode(OpenAIChatLogprobs.self, from: Data(logprobsJSON.utf8))
        let probeConf = VoiceRouteClient.letterLogprobMargin(from: confident)
        XCTAssertEqual(probeConf.choice, "B")
        XCTAssertEqual(probeConf.margin, 4.19, accuracy: 0.01)
        XCTAssertFalse(SpeechRoute.shouldEscalateThinking(
            probe: probeConf, directAnswer: "The answer is B.", finishReason: "stop"
        ))
        XCTAssertTrue(SpeechRoute.shouldEscalateThinking(
            probe: probeConf, directAnswer: "The answer is A.", finishReason: "stop"
        ))
        XCTAssertTrue(SpeechRoute.shouldEscalateThinking(
            probe: VoiceRouteClient.UncertaintyProbe(choice: "B", margin: 1.1),
            directAnswer: "The answer is B.", finishReason: "stop"
        ))
        XCTAssertTrue(SpeechRoute.shouldEscalateThinking(
            probe: probeConf, directAnswer: "The answer is B.", finishReason: "length"
        ))
    }
}
